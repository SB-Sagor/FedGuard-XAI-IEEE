"""Download the two public Ethereum fraud datasets used in FedGuard-XAI."""
from pathlib import Path
import urllib.request

DATA_DIR = Path(__file__).resolve().parent

URLS = {
    "transaction_dataset.csv": (
        "https://raw.githubusercontent.com/pankaj-00/"
        "Ethereum-Fraud-Detection/master/transaction_dataset.csv"
    ),
    "fusechain_address_level.parquet": (
        "https://huggingface.co/datasets/Nileshka/fusechain-data/"
        "resolve/main/address_level_fused.parquet"
    ),
}


def download_all(force: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in URLS.items():
        dest = DATA_DIR / filename
        if dest.exists() and not force:
            print(f"[SKIP] {filename} already exists ({dest.stat().st_size / 1e6:.2f} MB)")
            continue
        print(f"[DOWNLOAD] {filename} <- {url}")
        urllib.request.urlretrieve(url, dest)
        print(f"[OK] {filename} ({dest.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    download_all()
