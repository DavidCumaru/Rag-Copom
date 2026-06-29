from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

BCB_API_BASE = "https://www.bcb.gov.br/api/servico/sitebcb/copom"
BCB_ATAS_LIST_URL = f"{BCB_API_BASE}/atas"
BCB_ATA_DETAIL_URL = f"{BCB_API_BASE}/atas_detalhes"

DEFAULT_NUM_ATAS = 20
