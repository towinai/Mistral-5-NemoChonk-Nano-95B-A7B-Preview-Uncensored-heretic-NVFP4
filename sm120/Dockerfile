# NemoChonk-Nano on RTX PRO 6000 (sm_120): Mistral's vLLM fork + sojufx's SM12x patch (Apache-2.0), x86_64.
FROM vllm/vllm-openai:hy4-flash
USER root
ARG WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
ENV UV_HTTP_TIMEOUT=300
RUN pip uninstall -y vllm >/dev/null 2>&1 || true
COPY engine/requirements /tmp/nc-req
RUN uv pip install --system -r /tmp/nc-req/cuda.txt \
      "https://wheels.vllm.ai/${WHEEL_COMMIT}/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_x86_64.whl" \
 && uv pip install --system 'flashinfer-python==0.7.6.post1'
COPY engine/vllm /tmp/fork-vllm
RUN cp -a /tmp/fork-vllm/. "$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/vllm/" && rm -rf /tmp/fork-vllm
COPY patch-flashinfer.py /tmp/patch-flashinfer.py
ENV CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 FLASHINFER_CUDA_ARCH_LIST=12.0a MAX_JOBS=32
RUN python3 /tmp/patch-flashinfer.py \
 && python3 -c 'from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module; gen_cutlass_fused_moe_sm120_module().build(verbose=False)'
ENTRYPOINT ["python3", "-m", "vllm.entrypoints.cli.main"]
