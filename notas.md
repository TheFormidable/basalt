Basalt (puerto no oficial), al día con el original 354283a. Código: rama `macos-intel-354283a`. El servidor va en `serve/` del código.

Para Mac Intel (macOS 15, AVX2) con GPU NVIDIA RTX 50 y el driver [xnu-nvg](https://github.com/TheFormidable/xnu-nvg), experimental. **Versión previa**, probada solo en una RTX 5050 de 8 GB. No lleva bibliotecas de NVIDIA ni modelos: el instalador descarga las bibliotecas de NVIDIA.

**Probado:** motor y servidor generan texto (Qwen4-35B NVFP4, 74 a 80 t/s en la segunda petición).

**No verificado:** otros modelos e instalación desde cero.
