import json
import pandas as pd
from .paths import CONFIG
from .errors import CanteenError

ITEM_FIELDS = ["item_id", "item_name", "price", "unit_cost", "salvage_value",
               "shortage_penalty", "shelf_life_hours", "max_safe_batch"]


def load_config(path=CONFIG):
    if not path.exists():
        raise CanteenError(f"Config file not found: {path}")
    try:
        cfg = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise CanteenError(f"Config is not valid JSON: {e}")
    validate(cfg)
    return cfg


def validate(cfg):
    if not cfg.get("items"):
        raise CanteenError("Config has no items.")
    seen = set()
    for it in cfg["items"]:
        miss = [f for f in ITEM_FIELDS if f not in it]
        if miss:
            raise CanteenError(f"Item {it.get('item_id','?')} missing fields: {miss}")
        if it["item_id"] in seen:
            raise CanteenError(f"Duplicate item_id {it['item_id']}")
        seen.add(it["item_id"])
        if not (it["price"] > it["unit_cost"] >= it["salvage_value"] >= 0):
            raise CanteenError(f"{it['item_id']}: need price > unit_cost >= salvage_value >= 0")
        if it["shortage_penalty"] < 0 or it["max_safe_batch"] <= 0 or it["shelf_life_hours"] <= 0:
            raise CanteenError(f"{it['item_id']}: invalid penalty / max_safe_batch / shelf_life_hours")


def items_frame(cfg):
    df = pd.DataFrame(cfg["items"]).set_index("item_id", drop=False)
    # Overage cost = money sunk into a unit that is not sold (net of salvage).
    df["overage_cost"] = df["unit_cost"] - df["salvage_value"]
    # Underage cost = lost margin + goodwill/shortage penalty.
    df["underage_cost"] = (df["price"] - df["unit_cost"]) + df["shortage_penalty"]
    return df
