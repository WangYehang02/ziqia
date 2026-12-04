```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt dgl==1.1.3
mkdir -p raw
python prepare.py --datasets tfinance elliptic --sources
```

Place the listed T-Finance and Elliptic files in `raw/`.

```sh
python prepare.py --source-dir raw
python run.py --device cuda
python evaluate.py
```
