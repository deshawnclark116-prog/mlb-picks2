import datetime as dt

from nhl_v2_cutoff_watch import wake_times

NOW = dt.datetime(2026, 12, 11, 20, 0, tzinfo=dt.timezone.utc)


def sched(*games):
    return {"gameWeek": [{"date": "2026-12-11", "games": list(games)}]}


def game(start, state="FUT", gtype=2):
    return {"gameType": gtype, "gameState": state, "startTimeUTC": start}


def test_wakes_ten_minutes_before_each_cutoff():
    t = wake_times(sched(game("2026-12-12T00:00:00Z")), NOW)
    assert [x.strftime("%H:%M") for x in t] == ["22:20", "23:20"]          # T90, T30 (T24H already passed)


def test_games_sharing_a_start_share_wake_times_and_started_or_preseason_games_skipped():
    t = wake_times(sched(game("2026-12-12T00:00:00Z"), game("2026-12-12T00:00:00Z"),
                         game("2026-12-12T00:00:00Z", state="LIVE"), game("2026-12-12T00:00:00Z", gtype=1)), NOW)
    assert len(t) == 2


def test_next_day_games_get_their_24h_window():
    t = wake_times(sched(game("2026-12-12T23:00:00Z")), NOW)
    assert t[0].strftime("%m-%d %H:%M") == "12-11 22:50"
