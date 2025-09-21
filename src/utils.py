from __future__ import annotations
import datetime as dt
from typing import Optional

def parse_date(s: Optional[str]):
    if not s or str(s).lower() == "today":
        return dt.date.today().isoformat()
    return s
