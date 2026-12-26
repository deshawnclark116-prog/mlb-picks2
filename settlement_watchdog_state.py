"""Durable transactional breaker/outbox. Use a persistent SQLite filesystem.

This module never sends notifications or writes forecasts/grades. A deployment
must mount durable storage and supply a transport that acknowledges delivery.
"""
import sqlite3, json
from settlement_quality_gate import utc

class BreakerStore:
    def __init__(self,path):
        self.db=sqlite3.connect(path,timeout=10)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS breaker(provider TEXT PRIMARY KEY, streak INTEGER NOT NULL,
          opened_at TEXT, last_observed TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS observations(provider TEXT, observation_id TEXT, PRIMARY KEY(provider,observation_id));
        CREATE TABLE IF NOT EXISTS alert_outbox(event_id TEXT PRIMARY KEY, provider TEXT NOT NULL,
          created_at TEXT NOT NULL, payload TEXT NOT NULL, delivered_at TEXT);
        """)
    def observe(self,provider,observation_id,observed_at,contract_error=False,success=False):
        if contract_error and success:raise ValueError("conflicting observation")
        now=utc(observed_at).isoformat()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            before=self.db.execute("SELECT streak,opened_at,last_observed FROM breaker WHERE provider=?",(provider,)).fetchone()
            if before and utc(now)<utc(before[2]):raise ValueError("stale observation")
            if not self.db.execute("INSERT OR IGNORE INTO observations VALUES(?,?)",(provider,observation_id)).rowcount:
                return before
            streak,opened=(before[:2] if before else (0,None))
            if success:streak,opened=0,None
            elif contract_error:
                streak+=1
                if streak>=2 and opened is None:
                    opened=now
                    payload={"code":"PROVIDER_CONTRACT_FAILURE","provider":provider,"opened_at_utc":opened}
                    self.db.execute("INSERT INTO alert_outbox VALUES(?,?,?,?,NULL)",(provider+":"+observation_id,provider,now,json.dumps(payload)))
            self.db.execute("INSERT INTO breaker VALUES(?,?,?,?) ON CONFLICT(provider) DO UPDATE SET streak=excluded.streak,opened_at=excluded.opened_at,last_observed=excluded.last_observed",(provider,streak,opened,now))
        return streak,opened,now
    def pending(self):
        return self.db.execute("SELECT event_id,payload FROM alert_outbox WHERE delivered_at IS NULL ORDER BY created_at,event_id").fetchall()
    def acknowledge(self,event_id,delivered_at):
        """Only call after receipt from actual notification transport."""
        with self.db:
            self.db.execute("UPDATE alert_outbox SET delivered_at=? WHERE event_id=? AND delivered_at IS NULL",(utc(delivered_at).isoformat(),event_id))
    def close(self):self.db.close()
