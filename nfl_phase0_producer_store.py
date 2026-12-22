"""Only the live joint shadow store uses this adapter; forecasts stay immutable."""
import hashlib,json
from pathlib import Path
from datetime import timezone
import nfl_phase1_store as ST
from research.nfl_v3_phase0.nfl_phase0_source_capture import capture

class ProducerStore(ST.Store):
    def __init__(self,root,kicks):
        super().__init__(root,"forecasts")
        self.receipt_root=Path(root)/"phase0_producer_receipts"
        self.kicks=kicks

    def _append_locked(self,name,header,records):
        before=set(self.batch_files())
        result=super()._append_locked(name,header,records)
        if not result["written"]:
            return result
        # The parent Store lock is still held. Only newly finalized exact
        # bytes are eligible; duplicate reruns cannot recertify old forecasts.
        try:
            new=set(self.batch_files())-before
            if len(new)!=1:
                raise RuntimeError("unexpected number of finalized batch files")
            path=new.pop()
            gid=header["game_id"]
            kick=self.kicks[gid].astimezone(timezone.utc).isoformat()
            rid="producer-"+hashlib.sha256((header["run_id"]+"|"+path.name).encode()).hexdigest()[:24]
            p=capture(self.receipt_root,path.read_bytes(),"v2_joint",gid,kick,header["horizon"],rid)
            row=json.loads(p.read_text())
            print("PHASE0_PRODUCER_CAPTURE",gid,header["horizon"],rid,
                  row["metadata"]["producer_capture_timely"],row["certified"],flush=True)
        except Exception as e:
            # Receipt failure must be visible but may not invalidate forecasts.
            print("PHASE0_PRODUCER_CAPTURE_FAILED",header.get("game_id"),header.get("horizon"),type(e).__name__,str(e)[:300],flush=True)
        return result
