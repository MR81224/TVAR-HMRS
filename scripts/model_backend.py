"""vLLM wrapper adapted from the project inference script."""
import sys

class VLLMEngine:
    """Thin wrapper around vLLM's LLM class for vision-language inference."""

    def __init__(self, model_name: str, max_model_len: int=4096, gpu_memory_utilization: float=0.9, tensor_parallel_size: int=1, dtype: str='auto', trust_remote_code: bool=True):
        try:
            from vllm import LLM, SamplingParams
        except ImportError:
            sys.exit('[ERROR] vLLM is not installed.\nInstall it with:  pip install vllm')
        self.model_name = model_name
        self.SamplingParams = SamplingParams
        print(f'[INFO] Loading model: {model_name}')
        try:
            self.llm = LLM(model=model_name, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization, tensor_parallel_size=tensor_parallel_size, dtype=dtype, trust_remote_code=trust_remote_code, enforce_eager=True, limit_mm_per_prompt={'image': 64})
        except TypeError:
            print('[INFO] limit_mm_per_prompt not supported by this vLLM version — loading without it.')
            self.llm = LLM(model=model_name, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization, tensor_parallel_size=tensor_parallel_size, dtype=dtype, trust_remote_code=trust_remote_code, enforce_eager=True)
        print(f'[INFO] Model loaded successfully.')

    def generate(self, messages: list[dict], max_new_tokens: int=512, temperature: float=0.0, top_p: float=1.0) -> str:
        """
        Run inference on a single conversation (list of message dicts).
        Returns the generated text string.

        NOTE: vLLM's llm.chat() always expects a *list of conversations*,
        i.e. List[List[dict]].  We wrap the single conversation in [messages]
        so the call is identical to batched vLLM scripts:
            llm.chat(conversations, sampling_params)
        where conversations = [[msg1, msg2, ...], [msg1, msg2, ...], ...]
        """
        sampling_params = self.SamplingParams(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        outputs = self.llm.chat([messages], sampling_params, use_tqdm=False)
        if outputs and outputs[0].outputs:
            return outputs[0].outputs[0].text.strip()
        return ''
