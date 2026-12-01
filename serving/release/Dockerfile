FROM ghcr.io/swiss-ai/vllm_apertus_1.5_release@sha256:634973c5d8a2bd542ae9f7b95bf7a271858a842cdc873b2214671079dd9c1ea9

COPY serving/patches/vllm-apertus-image-token.patch \
     serving/patches/vllm-apertus-eagle3-aux-layers.patch \
     serving/patches/vllm-apertus-dspark-mrv2-inner.patch \
     serving/patches/vllm-apertus-dspark-anchor-layout.patch /opt/apertus-dspark/patches/
COPY --chmod=0755 serving/release/serve-dspark.sh /usr/local/bin/serve-dspark

RUN git -C /workspace/vllm apply -p3 \
      /opt/apertus-dspark/patches/vllm-apertus-image-token.patch \
      /opt/apertus-dspark/patches/vllm-apertus-eagle3-aux-layers.patch \
      /opt/apertus-dspark/patches/vllm-apertus-dspark-mrv2-inner.patch \
      /opt/apertus-dspark/patches/vllm-apertus-dspark-anchor-layout.patch

ENTRYPOINT []
CMD ["serve-dspark"]
