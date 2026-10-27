"""Train fixed market-wide signal experiments within the existing trial budget."""
import json
from quant_stock.market_training import PROJECT_ROOT, clock, run_training, write_json

if __name__ == "__main__":
    try:
        result = run_training()
    except Exception as error:
        write_json(PROJECT_ROOT / "outputs/market/training/status.json",
                   {"status": "failed", "error": str(error), "updated_at": clock()})
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
