"""Attention selection and local-only telemetry for the frozen 4.60 trainer."""
from contextlib import contextmanager, ExitStack
import os


def requested():
    # Standalone users may also set the familiar client variable. Never
    # propagate arbitrary client flags into the worker.
    return os.environ.get('SENECA_LAB_ATTN', os.environ.get('CROWDGPT_ATTN', '')).strip().lower() == 'cudnn'


def observed(keys):
    """Recognize dispatcher and Inductor ATen names from a real warm-up step."""
    names = {k.partition('.')[0] for k in keys}
    pairs = {
        'cudnn': ('_scaled_dot_product_cudnn_attention', '_cudnn_attention_forward'),
        'efficient': ('_scaled_dot_product_efficient_attention', '_efficient_attention_forward'),
        'flash': ('_scaled_dot_product_flash_attention', '_flash_attention_forward'),
    }
    found = set()
    for label, (op, direct) in pairs.items():
        forward = {'aten::'+op, 'aten::'+direct}
        backward = {'aten::'+op+'_backward', 'aten::'+direct.replace('_forward','_backward')}
        if names & (forward | backward):
            if not (names & forward and names & backward):
                return None
            found.add(label)
    if 'aten::_scaled_dot_product_attention_math' in names:
        found.add('math')
    if len(found)>1:
        return 'mixed'
    return next(iter(found), None)


@contextmanager
def only_cudnn():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.backends import cuda
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        if (not cuda.cudnn_sdp_enabled() or cuda.math_sdp_enabled()
                or cuda.flash_sdp_enabled() or cuda.mem_efficient_sdp_enabled()):
            raise RuntimeError('cuDNN attention was not exclusive')
        yield


def preflight(torch, client, device):
    # Same layout and GQA shape as the two-row 4096-token RTX 5080 experiment.
    def tensor(heads):
        return torch.zeros((2,4096,heads,96), device=device, dtype=torch.bfloat16,
                           requires_grad=True).transpose(1,2)
    q,k,v = tensor(16),tensor(4),tensor(4)
    y = client.crowd_v17.kernels._attn_sdpa(q,k,v)
    torch.autograd.grad(y,(q,k,v),torch.ones_like(y))
    torch.cuda.synchronize()
    if 'cudnn' not in type(y.grad_fn).__name__.lower():
        raise RuntimeError('cuDNN preflight failed')


class Attention:
    def __init__(self):
        self.stack = ExitStack()
        self.forced = False
        self.fallback = os.getenv('SENECA_LAB_ATTN') == 'fallback'
        self.active = None
        self.selector = None

    def select(self, torch, client, device, bf, dtype, emit):
        selector = self.selector = client.kernel_select
        self.device = device
        self.cuda = device.type == 'cuda' and not getattr(torch.version, 'hip', None)
        def choose():
            return selector._select_attention(device,4096,(bf,dtype),emit)
        if requested() and bf and self.cuda:
            kernels = client.crowd_v17.kernels._ATTN_KERNELS
            original = kernels['sdpa']

            def candidate(q,k,v):
                # The FP32 reference is computed on CPU and still needs math SDPA.
                if not q.is_cuda:
                    return original(q,k,v)
                with only_cudnn():
                    return original(q,k,v)

            try:
                if not torch.backends.cudnn.is_available():
                    raise RuntimeError('cuDNN unavailable')
                kernels['sdpa'] = candidate
                try:
                    choice = choose()
                finally:
                    kernels['sdpa'] = original
                report = selector._ATTN_REPORT[selector._attn_key(device)]
                if choice != 'sdpa' or report['tried'].get('sdpa') != 'ok':
                    raise RuntimeError('cuDNN failed training checks')
                # Scope this override to one disposable worker. Keep the original
                # SDPA function inside the compiled graph, including backward.
                self.stack.enter_context(only_cudnn())
                preflight(torch,client,device)
                self.forced = True
                self.active = 'checking'
                return choice
            except (RuntimeError, ValueError, ImportError, AttributeError, TypeError, OSError):
                self.stack.close()
                selector._reset_attention_choice()
                self.fallback = True
                print('cuDNN unavailable. Repeating attention setup on Auto.', flush=True)
            torch.cuda.empty_cache()
        elif requested():
            self.fallback = True
        choice = choose()
        self.active = choice
        return choice

    def current(self):
        if self.selector is not None:
            policy = self.selector._attention_kernel(self.device)
            if policy != 'sdpa':
                return policy
        return self.active

    def fields(self):
        kernel = self.current()
        return dict(attention=kernel, fallback=self.fallback) if kernel else {}

    def check_policy(self):
        if self.forced and self.selector._attention_kernel(self.device) != 'sdpa':
            raise RuntimeError('cuDNN attention was demoted during training')

    @contextmanager
    def warmup(self, torch):
        """One CPU operator trace, no tensor data, outside measured windows."""
        self.check_policy()
        if not self.cuda or self.selector._attention_kernel(self.device) != 'sdpa':
            yield
            return
        trace = None
        try:
            trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
            trace.start()
        except Exception:
            trace = None
        try:
            yield
        finally:
            if trace is not None:
                try:
                    trace.stop()
                    kernel = observed(e.key for e in trace.key_averages())
                    if kernel:
                        self.active = kernel
                except Exception:
                    pass
        if self.forced and self.current() != 'cudnn':
            raise RuntimeError('Unconfirmed cuDNN training kernel')
