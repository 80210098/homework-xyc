"""Download the exact course snapshot and verify its upstream weight digest."""
import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

REVISION = '1720e3e3357cfe1e281542e223f8273b0890ca34'
SHA256 = '9d628fd971b700382ac6f65920a86f149777b2e748e0c955fb3b19695aa8f204'


def main():
    target = Path(__file__).resolve().parent/'vendor/laya'
    snapshot_download('convaiinnovations/laya-multilingual',revision=REVISION,local_dir=target,
                      allow_patterns=['config.json','encoder/config.json','rl_agent_config.json',
                                      'tokenizer/*','model.safetensors'])
    with (target/'model.safetensors').open('rb') as stream:
        actual = hashlib.file_digest(stream,'sha256').hexdigest()
    if actual != SHA256:
        raise RuntimeError(f'Weight checksum mismatch: {actual}')
    print(f'Verified {REVISION}: {target}')


if __name__ == '__main__':
    main()
