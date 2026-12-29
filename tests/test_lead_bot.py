from __future__ import annotations

import gc
import json
import random
import shutil
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from lead_bot.cli import main as cli_main
from lead_bot.models import HandoffPayload, IncomingMessage, Intent, LeadSession, LeadState
from lead_bot.nlu import classify_message, extract_budget_eur
from lead_bot.state_machine import LeadQualificationEngine
from lead_bot.storage import LeadStore


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("Presupuesto de 1.200€ cerrado", 1200.0),
        ("Around $1,500 for MVP", 1500.0),
        ("Podemos pagar 650 euros", 650.0),
        ("850.00 usd fixed price", 850.0),
        ("Sin cifra todavia", None),
        ("budget is $1000000", None),
        ("1200000 EUR", None),
        ("1000000€", None),
        ("1000 eurovision", None),
        ("€120.3456", None),
        ("850.50 EUR", 850.5),
        ("1.200,50€", 1200.5),
        ("$1,500.75", 1500.75),
        ("$100000", 100000.0),
        ("$500k", None),
        ("€500k", None),
        ("$500M", None),
        ("500k EUR", None),
        ("500EUR", 500.0),
        ("500€", 500.0),
        ("$1,500.", 1500.0),
    ],
)
def test_budget_extraction_formats(raw_text: str, expected: float | None) -> None:
    assert extract_budget_eur(raw_text) == expected


def test_spanish_multi_turn_qualification_and_webhook_dedup(tmp_path: Path) -> None:
    with LeadStore(tmp_path / "leads.db") as store:
        assert store.journal_mode() == "wal"
        engine = LeadQualificationEngine(store)

        t1 = engine.handle_message(
            IncomingMessage(channel="whatsapp", sender_id="u1", message_id="m1", text="Hola buenas")
        )
        assert t1.session.state == LeadState.AWAITING_SERVICE
        assert t1.session.lang == "es"

        t2 = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="u1",
                message_id="m2",
                text="Quiero un bot de WhatsApp urgente para mi clínica",
            )
        )
        assert t2.session.state == LeadState.AWAITING_BUDGET
        assert t2.session.service_need == "messaging_bot"
        assert t2.session.urgent is True

        # Webhook retry with identical message_id must be ignored idempotently
        dup = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="u1",
                message_id="m2",
                text="Quiero un bot de WhatsApp urgente para mi clínica",
            )
        )
        assert dup.duplicate is True
        assert dup.reply_text is None

        t3 = engine.handle_message(
            IncomingMessage(channel="whatsapp", sender_id="u1", message_id="m3", text="Sobre 1.100€")
        )
        assert t3.session.state == LeadState.HANDOFF_READY
        assert t3.handoff is not None
        assert t3.handoff.reason == "qualified_lead"
        assert t3.handoff.estimated_budget_eur == 1100.0
        assert len(store.pending_handoffs()) == 1


def test_english_single_shot_qualification_and_human_escape(tmp_path: Path) -> None:
    with LeadStore(tmp_path / "en.db") as store:
        engine = LeadQualificationEngine(store)

        one_shot = engine.handle_message(
            IncomingMessage(
                channel="telegram",
                sender_id="buyer_uk",
                message_id="tg1",
                text="Hi, we need a Python price monitor scraper, budget is $900",
            )
        )
        assert one_shot.session.lang == "en"
        assert one_shot.session.state == LeadState.HANDOFF_READY
        assert one_shot.handoff is not None
        assert one_shot.handoff.service_need == "web_scraping"

        esc = engine.handle_message(
            IncomingMessage(
                channel="web",
                sender_id="buyer_vip",
                message_id="w1",
                text="Hello, I would like to speak to a person please",
            )
        )
        assert esc.intent == Intent.HUMAN_ESCALATION
        assert esc.session.state == LeadState.HANDOFF_READY
        assert esc.handoff is not None
        assert esc.handoff.reason == "human_requested"


def test_spam_silently_blocked(tmp_path: Path) -> None:
    with LeadStore(tmp_path / "spam.db") as store:
        engine = LeadQualificationEngine(store)
        res = engine.handle_message(
            IncomingMessage(
                channel="web",
                sender_id="sp1",
                message_id="s1",
                text="Claim free crypto airdrop now!",
            )
        )
        assert res.session.state == LeadState.SPAM_BLOCKED
        assert res.reply_text is None
        assert store.pending_handoffs() == []


def test_cli_simulation_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "data" / "demo_conversation.json"
    db_file = tmp_path / "sim.db"

    rc = cli_main(["simulate", "--script", str(script), "--db", str(db_file), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["turns"]) == 6
    assert sum(1 for t in out["turns"] if t["duplicate"]) == 1
    assert len(out["handoff_queue"]) == 2


def test_complaint_optout_silences_thread_permanently_and_alerts_operator(tmp_path: Path) -> None:
    from lead_bot.models import IncomingMessage, Intent, LeadState
    from lead_bot.state_machine import LeadQualificationEngine
    from lead_bot.storage import LeadStore

    store = LeadStore(tmp_path / "optout.db")
    try:
        engine = LeadQualificationEngine(store)
        res1 = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="user_optout_1",
                message_id="m_opt_1",
                text="No me escribas mas, darme de baja RGPD",
            )
        )
        assert res1.intent == Intent.COMPLAINT_OPTOUT
        assert res1.session.state == LeadState.SILENCED
        assert res1.reply_text is None
        assert res1.handoff is not None and res1.handoff.reason == "complaint_optout" and res1.handoff.urgent is True

        # Follow-up message remains silent and does not duplicate operator ticket
        res2 = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="user_optout_1",
                message_id="m_opt_2",
                text="Hola, sigo aqui",
            )
        )
        assert res2.session.state == LeadState.SILENCED
        assert res2.reply_text is None
        assert res2.handoff is None
        assert len(store.pending_handoffs()) == 1
    finally:
        store.close()


def test_single_touch_warm_nudge_bounds_hours_and_failed_dispatch_skip(tmp_path: Path) -> None:
    from datetime import datetime, timedelta, timezone

    from lead_bot.models import IncomingMessage
    from lead_bot.state_machine import LeadQualificationEngine
    from lead_bot.storage import LeadStore

    store = LeadStore(tmp_path / "nudge.db")
    try:
        engine = LeadQualificationEngine(store)
        t0 = datetime(2026, 11, 22, 16, 0, tzinfo=timezone.utc)
        # 2 idle leads (20h old at t_run) + 1 silenced lead (must never be nudged)
        engine.handle_message(
            IncomingMessage(channel="whatsapp", sender_id="lead_fail_1", message_id="n1", text="Need web scraping", received_at=t0)
        )
        engine.handle_message(
            IncomingMessage(channel="telegram", sender_id="lead_ok_2", message_id="n2", text="Necesito un bot de WhatsApp", received_at=t0 + timedelta(minutes=5))
        )
        engine.handle_message(
            IncomingMessage(channel="whatsapp", sender_id="lead_silenced", message_id="n3", text="Please unsubscribe me", received_at=t0)
        )

        # Outside business hours (22:30) -> zero nudges sent
        night = datetime(2026, 11, 23, 22, 30, tzinfo=timezone.utc)
        assert engine.dispatch_warm_nudges(lambda _: True, now=night, max_nudges=2) == []

        # Inside business hours (12:00, 20h idle): first fails dispatch, second succeeds without wasting max_nudges=1
        midday = datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc)
        attempted: list[str] = []

        def _send(nudge) -> bool:
            attempted.append(nudge.sender_id)
            return nudge.sender_id != "lead_fail_1"

        sent = engine.dispatch_warm_nudges(_send, now=midday, max_nudges=1)
        assert attempted == ["lead_fail_1", "lead_ok_2"]
        assert len(sent) == 1 and sent[0].sender_id == "lead_ok_2" and sent[0].lang == "es"

        # Re-running never nudges lead_ok_2 a second time (single-touch idempotency)
        sent_again = engine.dispatch_warm_nudges(lambda n: n.sender_id == "lead_ok_2", now=midday, max_nudges=5)
        assert sent_again == []
    finally:
        store.close()


def test_nlu_word_boundary_no_false_positives() -> None:
    r1 = classify_message("Necesito informacion rapido por favor")
    assert r1.intent == Intent.UNKNOWN
    assert r1.service_need is None

    r2 = classify_message("Do you sell robot vacuum cleaners?")
    assert r2.intent == Intent.UNKNOWN
    assert r2.service_need is None

    r3 = classify_message("Quiero unas botas")
    assert r3.intent == Intent.UNKNOWN
    assert r3.service_need is None

    r4 = classify_message("Hola! Necesito extraer  datos de precios, es urgente!")
    assert r4.intent == Intent.SERVICE_INQUIRY
    assert r4.service_need == "web_scraping"
    assert r4.urgent is True

    r5 = classify_message("Hola!")
    assert r5.intent == Intent.GREETING

    r6 = classify_message("Please don't contact me again")
    assert r6.intent == Intent.COMPLAINT_OPTOUT

    for curly in ("Please don\u2019t contact me again", "Please don\u2018t contact me again"):
        res_curly = classify_message(curly)
        assert res_curly.intent == Intent.COMPLAINT_OPTOUT
        assert res_curly.urgent is True


def test_concurrent_same_sender_turns_atomic_and_dedup(tmp_path: Path) -> None:
    db_file = tmp_path / "race.db"
    with LeadStore(db_file) as store:
        engine = LeadQualificationEngine(store)
        barrier = threading.Barrier(2)

        def _send(msg_id: str, text: str):
            barrier.wait()
            return engine.handle_message(
                IncomingMessage(channel="whatsapp", sender_id="u_race", message_id=msg_id, text=text)
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_send, "m_service", "Quiero un bot de WhatsApp")
            f2 = pool.submit(_send, "m_budget", "Sobre 1.100€")
            r1, r2 = f1.result(), f2.result()

        assert not r1.duplicate and not r2.duplicate
        final = store.get_session("whatsapp", "u_race")
        assert final.state == LeadState.HANDOFF_READY
        assert final.service_need == "messaging_bot"
        assert final.estimated_budget_eur == 1100.0
        assert len(store.pending_handoffs()) == 1

    # 6-thread duplicate message_id storm across shared and separate LeadStore instances
    dedup_db = tmp_path / "dedup_storm.db"
    storm_barrier = threading.Barrier(6)

    def _dup_worker(idx: int):
        storm_barrier.wait()
        with LeadStore(dedup_db) as s:
            eng = LeadQualificationEngine(s)
            return eng.handle_message(
                IncomingMessage(
                    channel="telegram",
                    sender_id="storm_user",
                    message_id="same_msg",
                    text="Need a WhatsApp bot, budget $900",
                )
            )

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_dup_worker, range(6)))

    assert sum(1 for r in results if not r.duplicate) == 1
    assert sum(1 for r in results if r.duplicate) == 5
    with LeadStore(dedup_db) as s:
        assert len(s.pending_handoffs()) == 1


def test_commit_turn_propagates_non_duplicate_integrity_error(tmp_path: Path) -> None:
    with LeadStore(tmp_path / "integrity.db") as store:
        msg = IncomingMessage(channel="web", sender_id="u1", message_id="m_int", text="hola")
        session = LeadSession(channel="web", sender_id="u1", state=LeadState.HANDOFF_READY)
        broken_handoff = HandoffPayload.model_construct(
            sender_id="u1",
            channel=None,
            lang="es",
            reason="qualified_lead",
            service_need="messaging_bot",
            estimated_budget_eur=800.0,
            urgent=False,
        )
        with pytest.raises(sqlite3.IntegrityError):
            store.commit_turn(msg, session, handoff=broken_handoff)


def test_concurrent_dispatch_warm_nudges_single_send_and_exception_release(tmp_path: Path) -> None:
    db_file = tmp_path / "nudge_race.db"
    t0 = datetime(2026, 11, 22, 16, 0, tzinfo=timezone.utc)
    midday = datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc)

    with LeadStore(db_file) as store:
        engine = LeadQualificationEngine(store)
        engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="lead_race",
                message_id="nr1",
                text="Need web scraping",
                received_at=t0,
            )
        )

        barrier = threading.Barrier(4)
        send_calls: list[str] = []
        send_lock = threading.Lock()

        def _slow_send(nudge) -> bool:
            time.sleep(0.02)
            with send_lock:
                send_calls.append(nudge.sender_id)
            return True

        def _worker(_: int):
            barrier.wait()
            return engine.dispatch_warm_nudges(_slow_send, now=midday, max_nudges=5)

        with ThreadPoolExecutor(max_workers=4) as pool:
            batches = list(pool.map(_worker, range(4)))

        assert len(send_calls) == 1
        assert sum(len(b) for b in batches) == 1

    # Exception in send_fn releases claim so a later retry succeeds
    with LeadStore(tmp_path / "nudge_exc.db") as store:
        engine = LeadQualificationEngine(store)
        engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="lead_retry",
                message_id="nr2",
                text="Need web scraping",
                received_at=t0,
            )
        )

        def _boom(_nudge) -> bool:
            raise RuntimeError("Gateway timeout")

        with pytest.raises(RuntimeError, match="Gateway timeout"):
            engine.dispatch_warm_nudges(_boom, now=midday, max_nudges=1)

        retried = engine.dispatch_warm_nudges(lambda _: True, now=midday, max_nudges=1)
        assert len(retried) == 1 and retried[0].sender_id == "lead_retry"


def test_mixed_naive_and_offset_datetimes_nudge_and_sort(tmp_path: Path) -> None:
    tz_plus2 = timezone(timedelta(hours=2))
    older_offset = datetime(2026, 11, 22, 17, 30, tzinfo=tz_plus2)  # 15:30 UTC
    newer_naive = datetime(2026, 11, 22, 16, 0)  # naive -> 16:00 UTC

    with LeadStore(tmp_path / "tz_nudge.db") as store:
        engine = LeadQualificationEngine(store)
        engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="lead_newer",
                message_id="tz1",
                text="Need web scraping",
                received_at=newer_naive,
            )
        )
        engine.handle_message(
            IncomingMessage(
                channel="telegram",
                sender_id="lead_older",
                message_id="tz2",
                text="Necesito un bot de WhatsApp",
                received_at=older_offset,
            )
        )

        naive_now = datetime(2026, 11, 23, 12, 0)
        stale = store.find_stale_leads_for_nudge(naive_now)
        assert [s.sender_id for s in stale] == ["lead_older", "lead_newer"]

        sent = engine.dispatch_warm_nudges(lambda _: True, now=naive_now, max_nudges=2)
        assert [n.sender_id for n in sent] == ["lead_older", "lead_newer"]


def test_dispatch_warm_nudges_skips_lead_qualified_during_toctou_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "toctou_nudge.db"
    t0 = datetime(2026, 11, 22, 16, 0, tzinfo=timezone.utc)
    midday = datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc)

    with LeadStore(db_file) as store_a, LeadStore(db_file) as store_b:
        engine_a = LeadQualificationEngine(store_a)
        engine_b = LeadQualificationEngine(store_b)

        engine_a.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="toctou-lead",
                message_id="m1",
                text="Need web scraping",
                received_at=t0,
            )
        )
        assert store_a.record_nudge_sent("whatsapp", "missing-lead", midday, "hi") is False

        orig_find = store_a.find_stale_leads_for_nudge

        def _interleaved_find(now: datetime, **kwargs):
            stale = orig_find(now, **kwargs)
            engine_b.handle_message(
                IncomingMessage(
                    channel="whatsapp",
                    sender_id="toctou-lead",
                    message_id="m2",
                    text="Budget is 1.200 EUR",
                    received_at=midday,
                )
            )
            return stale

        monkeypatch.setattr(store_a, "find_stale_leads_for_nudge", _interleaved_find)
        send_calls: list[str] = []
        sent = engine_a.dispatch_warm_nudges(
            lambda n: send_calls.append(n.sender_id) or True,
            now=midday,
            max_nudges=5,
        )
        assert sent == []
        assert send_calls == []
        assert store_b.get_session("whatsapp", "toctou-lead").state == LeadState.HANDOFF_READY


def test_gdpr_rgpd_inquiry_vs_optout_discrimination(tmp_path: Path) -> None:
    for benign in (
        "¿Vuestro bot cumple con RGPD?",
        "Is this GDPR compliant?",
        "Necesito API workflow con DPA GDPR",
    ):
        res = classify_message(benign)
        assert res.intent != Intent.COMPLAINT_OPTOUT

    with LeadStore(tmp_path / "gdpr.db") as store:
        engine = LeadQualificationEngine(store)
        t = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="gdpr_q",
                message_id="gq1",
                text="¿Vuestro bot cumple con RGPD?",
            )
        )
        assert t.session.state != LeadState.SILENCED

    for idx, optout in enumerate((
        "Quiero darme de baja",
        "Solicito darse de baja",
        "GDPR delete my data",
        "Quiero ejercer derecho al olvido RGPD y borrar mis datos",
        "opt-out please",
    )):
        res = classify_message(optout)
        assert res.intent == Intent.COMPLAINT_OPTOUT, f"Failed opt-out #{idx}: {optout}"


def test_nlu_panel_solar_precios_and_human_multispace_guards() -> None:
    for solar in (
        "Necesito un panel solar",
        "Presupuesto solar panel 5000€",
        "Quiero instalar un panel fotovoltaico",
    ):
        res = classify_message(solar)
        assert res.service_need is None

    assert classify_message("Quiero un panel de control B2B").service_need == "b2b_automation"
    assert classify_message("Need an admin panel").service_need == "b2b_automation"

    g = classify_message("Hola, ¿qué precios tenéis?")
    assert g.intent == Intent.GREETING
    assert g.service_need is None

    bot_q = classify_message("¿Qué precios tenéis para un bot de WhatsApp?")
    assert bot_q.service_need == "messaging_bot"

    scrape_q = classify_message("Necesito monitorizar precios de competencia")
    assert scrape_q.service_need == "web_scraping"

    h1 = classify_message("Quiero hablar   con\tuna  persona")
    assert h1.intent == Intent.HUMAN_ESCALATION
    h2 = classify_message("Can I talk to   a   human?")
    assert h2.intent == Intent.HUMAN_ESCALATION

    not_human = classify_message("Is this real personal data?")
    assert not_human.intent != Intent.HUMAN_ESCALATION


def test_budget_k_m_suffixes_and_multi_amount_skip() -> None:
    cases = [
        ("$3k", 3000.0),
        ("€1.5k", 1500.0),
        ("2,5k€", 2500.0),
        ("10k EUR", 10000.0),
        ("$0.2M", 200000.0),
        ("0.1M€", 100000.0),
        ("$10 setup, total $1,500", 1500.0),
        ("€5/mes o $3k anual", 3000.0),
        ("$500k o $2k", 2000.0),
        ("$49.99 y luego $50", 50.0),
        ("$100 más IVA", 100.0),
    ]
    for raw, expected in cases:
        assert extract_budget_eur(raw) == expected, f"Mismatch for {raw!r}"

    for rejected in ("4k video", "100k followers", "$100M", "$1M", "3kg EUR"):
        assert extract_budget_eur(rejected) is None, f"Should reject {rejected!r}"


def test_seeded_nlu_adversarial_fuzzing() -> None:
    rng = random.Random(20261123)
    spaces = [" ", "\t", "\n", "  "]
    noise_low = ["$5", "€10", "15 EUR", "$49"]
    valid_budgets = [
        ("$3k", 3000.0),
        ("€1.5k", 1500.0),
        ("2,5k€", 2500.0),
        ("0.15M€", 150000.0),
        ("$1,250", 1250.0),
        ("800 euros", 800.0),
    ]
    for _ in range(250):
        sep1 = rng.choice(spaces)
        sep2 = rng.choice(spaces)
        b_str, b_val = rng.choice(valid_budgets)
        prefix = f"Setup {rng.choice(noise_low)}{sep1}y{sep2}" if rng.random() < 0.7 else ""
        msg = f"Hola{sep1}¿cumple con RGPD?{sep2}Presupuesto{sep1}{prefix}{b_str}"
        if rng.random() < 0.3:
            msg = msg.replace("'", "\u2019")
        res = classify_message(msg)
        assert res.intent != Intent.COMPLAINT_OPTOUT
        assert res.service_need is None
        assert res.budget_eur == b_val


@pytest.mark.parametrize("bad_text", [" ", "\t\n", "\u00a0  "])
def test_incoming_message_rejects_whitespace_only(bad_text: str) -> None:
    with pytest.raises(ValidationError):
        IncomingMessage(channel="whatsapp", sender_id="u1", message_id="m1", text=bad_text)


@pytest.mark.parametrize("bad_id", ["  ", " a ", "\t\n"])
def test_incoming_message_rejects_blank_or_short_ids(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        IncomingMessage(channel="whatsapp", sender_id=bad_id, message_id="m1", text="hola")
    with pytest.raises(ValidationError):
        IncomingMessage(channel="whatsapp", sender_id="u1", message_id=bad_id, text="hola")


def test_out_of_order_messages_preserve_monotonic_updated_at_and_slots(tmp_path: Path) -> None:
    t1 = datetime(2026, 11, 22, 10, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 22, 12, 0, tzinfo=timezone.utc)
    with LeadStore(tmp_path / "ooo.db") as store:
        engine = LeadQualificationEngine(store)
        r_new = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="u_ooo",
                message_id="m_new",
                text="Necesito un bot de WhatsApp, presupuesto 1.500€",
                received_at=t2,
            )
        )
        assert r_new.session.state == LeadState.HANDOFF_READY
        assert r_new.session.lang == "es"
        assert r_new.session.updated_at == t2

        # Delayed older message in English for another service must not clobber updated_at/lang/slots
        r_old = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="u_ooo",
                message_id="m_old",
                text="Hi, looking for a web scraper around $800",
                received_at=t1,
            )
        )
        assert r_old.session.updated_at == t2
        assert r_old.session.lang == "es"
        assert r_old.session.service_need == "messaging_bot"
        assert r_old.session.estimated_budget_eur == 1500.0
        assert len(store.pending_handoffs()) == 1

        # Direct store.commit_turn regression check on monotonic updated_at
        stale_session = r_new.session.model_copy(update={"updated_at": t1})
        stale_msg = IncomingMessage(channel="whatsapp", sender_id="u_ooo", message_id="m_direct", text="hi", received_at=t1)
        assert store.commit_turn(stale_msg, stale_session) is True
        assert store.get_session("whatsapp", "u_ooo").updated_at == t2


def test_warm_nudge_europe_madrid_cet_cest_and_dst_boundaries(tmp_path: Path) -> None:
    # Winter CET (UTC+1): 08:30 UTC == 09:30 CET, 20:00 UTC == 21:00 CET
    # Summer CEST (UTC+2): 07:30 UTC == 09:30 CEST, 19:00 UTC == 21:00 CEST
    # DST transitions in 2026: March 29 (spring forward), October 25 (fall back)
    cases = [
        (datetime(2026, 1, 15, 8, 29, tzinfo=timezone.utc), False),
        (datetime(2026, 1, 15, 8, 30, tzinfo=timezone.utc), True),
        (datetime(2026, 1, 15, 20, 0, tzinfo=timezone.utc), True),
        (datetime(2026, 1, 15, 20, 1, tzinfo=timezone.utc), False),
        (datetime(2026, 7, 15, 7, 29, tzinfo=timezone.utc), False),
        (datetime(2026, 7, 15, 7, 30, tzinfo=timezone.utc), True),
        (datetime(2026, 7, 15, 19, 0, tzinfo=timezone.utc), True),
        (datetime(2026, 7, 15, 19, 1, tzinfo=timezone.utc), False),
        (datetime(2026, 3, 29, 7, 30, tzinfo=timezone.utc), True),
        (datetime(2026, 10, 25, 8, 30, tzinfo=timezone.utc), True),
        (datetime(2026, 10, 25, 8, 29, tzinfo=timezone.utc), False),
    ]
    with LeadStore(tmp_path / "dst.db") as store:
        engine = LeadQualificationEngine(store)
        for idx, (now_dt, should_send) in enumerate(cases):
            sender = f"u_dst_{idx}"
            engine.handle_message(
                IncomingMessage(
                    channel="whatsapp",
                    sender_id=sender,
                    message_id=f"m_dst_{idx}",
                    text="Need web scraping",
                    received_at=now_dt - timedelta(hours=18),
                )
            )
            sent = engine.dispatch_warm_nudges(lambda n, s=sender: n.sender_id == s, now=now_dt, max_nudges=5)
            assert any(n.sender_id == sender for n in sent) is should_send, (
                f"Failed DST boundary at {now_dt.isoformat()}"
            )


def test_warm_nudge_toctou_fresh_reply_skips_nudge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "toctou_fresh.db"
    t0 = datetime(2026, 11, 22, 16, 0, tzinfo=timezone.utc)
    midday = datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc)

    with LeadStore(db_file) as store_a, LeadStore(db_file) as store_b:
        engine_a = LeadQualificationEngine(store_a)
        engine_b = LeadQualificationEngine(store_b)
        engine_a.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="fresh-lead",
                message_id="m1",
                text="Need web scraping",
                received_at=t0,
            )
        )
        orig_find = store_a.find_stale_leads_for_nudge

        def _interleaved_reply(now: datetime, **kwargs):
            stale = orig_find(now, **kwargs)
            engine_b.handle_message(
                IncomingMessage(
                    channel="whatsapp",
                    sender_id="fresh-lead",
                    message_id="m2",
                    text="Hola",
                    received_at=midday,
                )
            )
            return stale

        monkeypatch.setattr(store_a, "find_stale_leads_for_nudge", _interleaved_reply)
        sent = engine_a.dispatch_warm_nudges(lambda _: True, now=midday, max_nudges=5)
        assert sent == []


def test_high_concurrency_16_thread_barrier_leadstore_and_nudge_storm(tmp_path: Path) -> None:
    db_file = tmp_path / "barrier16.db"
    barrier = threading.Barrier(16)

    def _worker(idx: int) -> list[bool]:
        barrier.wait()
        with LeadStore(db_file) as store:
            eng = LeadQualificationEngine(store)
            r1 = eng.handle_message(
                IncomingMessage(
                    channel="whatsapp",
                    sender_id=f"u_{idx % 4}",
                    message_id=f"uniq_{idx}",
                    text="Necesito un bot de WhatsApp, presupuesto 1.000€",
                )
            )
            r_dup = eng.handle_message(
                IncomingMessage(
                    channel="telegram",
                    sender_id="shared_dup",
                    message_id="shared_msg_id",
                    text="Need a scraper, budget $900",
                )
            )
            return [r1.duplicate, r_dup.duplicate]

    with ThreadPoolExecutor(max_workers=16) as pool:
        outcomes = list(pool.map(_worker, range(16)))

    assert all(o[0] is False for o in outcomes)
    assert sum(1 for o in outcomes if o[1] is False) == 1
    assert sum(1 for o in outcomes if o[1] is True) == 15

    # 8-thread warm nudge storm over 3 stale leads
    storm_db = tmp_path / "nudge_storm8.db"
    t0 = datetime(2026, 11, 22, 16, 0, tzinfo=timezone.utc)
    midday = datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc)
    with LeadStore(storm_db) as store:
        eng = LeadQualificationEngine(store)
        for i in range(3):
            eng.handle_message(
                IncomingMessage(
                    channel="whatsapp",
                    sender_id=f"stale_{i}",
                    message_id=f"sm_{i}",
                    text="Need web scraping",
                    received_at=t0,
                )
            )

    b8 = threading.Barrier(8)

    def _nudge_worker(_: int) -> int:
        b8.wait()
        with LeadStore(storm_db) as s:
            return len(LeadQualificationEngine(s).dispatch_warm_nudges(lambda _: True, now=midday, max_nudges=10))

    with ThreadPoolExecutor(max_workers=8) as pool:
        sent_counts = list(pool.map(_nudge_worker, range(8)))

    assert sum(sent_counts) == 3


def test_unicode_nfd_nfkc_and_zero_width_bypass_guards() -> None:
    # NFD decomposed Spanish accents & zero-width characters cannot evade NLU or validation
    res_nfd = classify_message("Hola, necesito automatizacio\u0301n y presupuesto $1\u200b,200")
    assert res_nfd.intent == Intent.SERVICE_INQUIRY
    assert res_nfd.service_need == "b2b_automation"
    assert res_nfd.budget_eur == 1200.0

    res_optout = classify_message("Quiero dar\u200bme de b\u200baja RGPD")
    assert res_optout.intent == Intent.COMPLAINT_OPTOUT

    res_nfkc = classify_message("Need \uff42\uff4f\uff54 \uff11\uff10\uff10\uff10\u20ac")
    assert res_nfkc.service_need == "messaging_bot"
    assert res_nfkc.budget_eur == 1000.0

    res_spam = classify_message("Claim free cryp\u200bto airdrop now")
    assert res_spam.intent == Intent.SPAM

    for zw in ("\u200b\u200c\u200d", "\ufeff  \u2060"):
        with pytest.raises(ValidationError):
            IncomingMessage(channel="whatsapp", sender_id="u1", message_id="m1", text=zw)
        with pytest.raises(ValidationError):
            IncomingMessage(channel="whatsapp", sender_id=zw, message_id="m1", text="hola")
        with pytest.raises(ValidationError):
            IncomingMessage(channel="whatsapp", sender_id="u1", message_id=zw, text="hola")


def test_leadstore_wal_busy_timeout_and_windows_rmtree_cleanup(tmp_path: Path) -> None:
    wal_dir = tmp_path / "wal_clean"
    wal_dir.mkdir()
    db_file = wal_dir / "clean.db"

    def _unclosed() -> None:
        s = LeadStore(db_file)
        assert s.journal_mode() == "wal"
        assert s._ensure_conn().execute("PRAGMA busy_timeout;").fetchone()[0] == 5000
        LeadQualificationEngine(s).handle_message(
            IncomingMessage(channel="whatsapp", sender_id="u_gc", message_id="m_gc", text="Hola")
        )

    _unclosed()
    gc.collect()
    shutil.rmtree(wal_dir)
    assert not wal_dir.exists()


def test_pareto_nlu_contract_locks_and_long_uncached_parity() -> None:
    from dataclasses import fields
    from lead_bot.nlu import NLUResult, detect_language

    assert tuple(f.name for f in fields(NLUResult)) == (
        "intent",
        "lang",
        "service_need",
        "budget_eur",
        "urgent",
    )
    assert classify_message("Gracias", "en").lang == "en"
    assert detect_language("¿hello?", "en") == "es"
    assert detect_language("¿hello need?", "en") == "en"
    assert detect_language("¿hello need?", "es") == "es"
    assert detect_language("¿hello need company?", "es") == "en"
    assert extract_budget_eur("presupuesto 4k") is None

    long_msg = ("hola " * 70) + "necesito bot whatsapp urgente 1.250€"
    assert len(long_msg) > 256
    res = classify_message(long_msg)
    assert res.intent == Intent.SERVICE_INQUIRY
    assert res.lang == "es"
    assert res.service_need == "messaging_bot"
    assert res.budget_eur == 1250.0
    assert res.urgent is True


def test_optout_supersedes_spam_and_enqueues_handoff(tmp_path: Path) -> None:
    phrases = (
        "Delete my data and stop sending me crypto airdrop spam",
        "Unsubscribe me from https://a.com https://b.com https://c.com",
        "Baja RGPD, deja de mandarme casino bonus",
        "No me escribas mas, baja RGPD! Ya van 3 links: https://a.com https://b.com https://c.com",
    )
    with LeadStore(tmp_path / "optout_spam.db") as store:
        engine = LeadQualificationEngine(store)
        for idx, text in enumerate(phrases):
            nlu = classify_message(text)
            assert nlu.intent == Intent.COMPLAINT_OPTOUT
            assert nlu.urgent is True
            res = engine.handle_message(
                IncomingMessage(
                    channel="whatsapp",
                    sender_id=f"gdpr_spam_{idx}",
                    message_id=f"gs_{idx}",
                    text=text,
                )
            )
            assert res.session.state == LeadState.SILENCED
            assert res.reply_text is None
            assert res.handoff is not None
            assert res.handoff.reason == "complaint_optout"
            assert res.handoff.urgent is True
        assert len(store.pending_handoffs()) == len(phrases)


def test_invisible_unicode_cf_and_marks_stripped_consistently(tmp_path: Path) -> None:
    for bad in ("\u00ad\u00ad", "\u034f\u034f", "\u2066\u2069", "\U000e0041\U000e0042"):
        with pytest.raises(ValidationError):
            IncomingMessage(channel="whatsapp", sender_id=bad, message_id="m1", text="hola")
        with pytest.raises(ValidationError):
            IncomingMessage(channel="whatsapp", sender_id="u1", message_id=bad, text="hola")
        with pytest.raises(ValidationError):
            IncomingMessage(channel="whatsapp", sender_id="u1", message_id="m1", text=bad)

    for optout in (
        "un\u00adsubscribe",
        "un\u2066subscribe",
        "stop\u034f messaging",
        "bor\u2066ra mis datos",
        "un\ufe0fsubscribe",
        "de\u00adlete my data",
        "ba\u00adja rgpd",
    ):
        assert classify_message(optout).intent == Intent.COMPLAINT_OPTOUT, repr(optout)

    for spam in (
        "cryp\u00adto airdrop",
        "ht\u00adtp://a.com ht\u00adtp://b.com ht\u00adtp://c.com",
    ):
        assert classify_message(spam).intent == Intent.SPAM, repr(spam)

    with LeadStore(tmp_path / "invisible_ids.db") as store:
        engine = LeadQualificationEngine(store)
        r1 = engine.handle_message(
            IncomingMessage(channel="whatsapp", sender_id="alice", message_id="m1", text="delete my data")
        )
        assert r1.duplicate is False
        assert r1.session.state == LeadState.SILENCED

        r_dup = engine.handle_message(
            IncomingMessage(channel="whatsapp", sender_id="alice", message_id="m\u00ad1", text="hello")
        )
        assert r_dup.duplicate is True

        r_bypass = engine.handle_message(
            IncomingMessage(channel="whatsapp", sender_id="alice\u00ad", message_id="m2", text="hello")
        )
        assert r_bypass.duplicate is False
        assert r_bypass.session.state == LeadState.SILENCED
        assert r_bypass.reply_text is None
        assert len(store.pending_handoffs()) == 1


def test_cross_sender_message_id_collision_and_legacy_migration(tmp_path: Path) -> None:
    from contextlib import closing

    with LeadStore(tmp_path / "cross_sender.db") as store:
        engine = LeadQualificationEngine(store)
        r_a = engine.handle_message(
            IncomingMessage(channel="telegram", sender_id="user_a", message_id="m1", text="hi")
        )
        assert r_a.duplicate is False

        r_b = engine.handle_message(
            IncomingMessage(channel="telegram", sender_id="user_b", message_id="m1", text="delete my data")
        )
        assert r_b.duplicate is False
        assert r_b.session.state == LeadState.SILENCED
        assert r_b.handoff is not None
        assert r_b.handoff.reason == "complaint_optout"

        r_b_retry = engine.handle_message(
            IncomingMessage(channel="telegram", sender_id="user_b", message_id="m1", text="delete my data")
        )
        assert r_b_retry.duplicate is True
        assert store.is_duplicate("telegram", "m1") is True
        assert store.is_duplicate("telegram", "m1", "user_c") is False

    # Legacy DB created with PRIMARY KEY (channel, message_id) migrates cleanly on open
    legacy_db = tmp_path / "legacy_pk.db"
    with closing(sqlite3.connect(str(legacy_db))) as conn:
        conn.execute(
            "CREATE TABLE processed_messages ("
            "channel TEXT NOT NULL, message_id TEXT NOT NULL, sender_id TEXT NOT NULL, "
            "received_at TEXT NOT NULL, PRIMARY KEY (channel, message_id))"
        )
        conn.execute(
            "INSERT INTO processed_messages (channel, message_id, sender_id, received_at) "
            "VALUES ('telegram', 'legacy_1', 'user_a', '2026-12-25T10:00:00+00:00')"
        )
        conn.commit()

    with LeadStore(legacy_db) as store:
        engine = LeadQualificationEngine(store)
        assert store.is_duplicate("telegram", "legacy_1", "user_a") is True
        assert store.is_duplicate("telegram", "legacy_1", "user_b") is False
        res = engine.handle_message(
            IncomingMessage(channel="telegram", sender_id="user_b", message_id="legacy_1", text="delete my data")
        )
        assert res.duplicate is False
        assert res.session.state == LeadState.SILENCED


def test_handoff_ready_and_out_of_order_sessions_resist_spam_downgrade(tmp_path: Path) -> None:
    t_old = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    t_new = datetime(2026, 12, 25, 10, 5, tzinfo=timezone.utc)
    t_after = datetime(2026, 12, 25, 10, 6, tzinfo=timezone.utc)

    with LeadStore(tmp_path / "spam_guard.db") as store:
        engine = LeadQualificationEngine(store)

        q1 = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="lead_urls",
                message_id="u1",
                text="I need web scraping, budget $1500",
                received_at=t_new,
            )
        )
        assert q1.session.state == LeadState.HANDOFF_READY

        # Spam payloads after HANDOFF_READY are silently dropped (reply_text=None) without downgrading state
        q_urls = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="lead_urls",
                message_id="u2",
                text="Target sites: https://a.com https://b.com https://c.com",
                received_at=t_after,
            )
        )
        assert q_urls.session.state == LeadState.HANDOFF_READY
        assert q_urls.reply_text is None

        q_ooo = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="lead_urls",
                message_id="u3",
                text="crypto airdrop",
                received_at=t_old,
            )
        )
        assert q_ooo.session.state == LeadState.HANDOFF_READY
        assert q_ooo.reply_text is None

        q_benign = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="lead_urls",
                message_id="u4",
                text="Thanks, when can we start?",
                received_at=t_after + timedelta(minutes=1),
            )
        )
        assert q_benign.session.state == LeadState.HANDOFF_READY
        assert q_benign.reply_text is not None

        a1 = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="lead_active",
                message_id="a1",
                text="Hola buenas",
                received_at=t_new,
            )
        )
        assert a1.session.state == LeadState.AWAITING_SERVICE

        a_ooo = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="lead_active",
                message_id="a2",
                text="crypto airdrop",
                received_at=t_old,
            )
        )
        assert a_ooo.session.state == LeadState.AWAITING_SERVICE
        assert a_ooo.reply_text is None

        a_spam = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="lead_active",
                message_id="a3",
                text="crypto airdrop",
                received_at=t_after,
            )
        )
        assert a_spam.session.state == LeadState.SPAM_BLOCKED
        assert a_spam.reply_text is None


@pytest.mark.parametrize(
    "bad_ts",
    ["0001-01-01T00:00:00+02:00", "9999-12-31T23:59:59-02:00"],
)
def test_ensure_utc_boundary_timestamps_raise_validation_error(bad_ts: str) -> None:
    from lead_bot.models import ensure_utc

    with pytest.raises(ValidationError):
        IncomingMessage.model_validate(
            {
                "channel": "whatsapp",
                "sender_id": "u1",
                "message_id": "m1",
                "text": "hi",
                "received_at": bad_ts,
            }
        )
    with pytest.raises(ValueError):
        ensure_utc(datetime.fromisoformat(bad_ts))


def test_transaction_failed_commit_rolls_back_and_does_not_poison_conn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Case A: COMMIT raises OperationalError while ROLLBACK succeeds -> connection stays clean and reusable
    class _FailCommitOnceConn(sqlite3.Connection):
        fail_commit = True

        def execute(self, sql: str, *args, **kwargs):
            if self.fail_commit and sql.strip().upper().startswith("COMMIT"):
                self.fail_commit = False
                raise sqlite3.OperationalError("simulated disk I/O error on COMMIT")
            return super().execute(sql, *args, **kwargs)

    db_a = tmp_path / "commit_fail_a.db"
    with LeadStore(db_a) as store:
        store._drop_conn()
        orig_connect = store._connect

        def _connect_fail_commit() -> sqlite3.Connection:
            conn = sqlite3.connect(
                str(store.db_path),
                timeout=5.0,
                check_same_thread=False,
                isolation_level=None,
                factory=_FailCommitOnceConn,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            return conn

        monkeypatch.setattr(store, "_connect", _connect_fail_commit)
        msg1 = IncomingMessage(channel="whatsapp", sender_id="u_cf", message_id="m_cf_1", text="Hola")
        sess1 = LeadSession(channel="whatsapp", sender_id="u_cf", state=LeadState.AWAITING_SERVICE)

        with pytest.raises(sqlite3.OperationalError, match="simulated disk I/O error on COMMIT"):
            store.commit_turn(msg1, sess1)

        assert store._tx_depth == 0
        assert store._conn_box[0] is not None
        assert store._conn_box[0].in_transaction is False
        assert store.is_duplicate("whatsapp", "m_cf_1", "u_cf") is False

        monkeypatch.setattr(store, "_connect", orig_connect)
        msg2 = IncomingMessage(channel="whatsapp", sender_id="u_cf", message_id="m_cf_2", text="Hola")
        assert store.commit_turn(msg2, sess1) is True
        assert store.is_duplicate("whatsapp", "m_cf_2", "u_cf") is True

    # Case B: Both COMMIT and ROLLBACK fail -> _drop_conn() discards poisoned connection and next turn recovers
    class _FailCommitAndRollbackConn(sqlite3.Connection):
        def execute(self, sql: str, *args, **kwargs):
            upper = sql.strip().upper()
            if upper.startswith("COMMIT"):
                raise sqlite3.OperationalError("simulated COMMIT failure")
            if upper.startswith("ROLLBACK"):
                raise sqlite3.OperationalError("simulated ROLLBACK failure")
            return super().execute(sql, *args, **kwargs)

    db_b = tmp_path / "commit_fail_b.db"
    with LeadStore(db_b) as store:
        store._drop_conn()
        orig_connect = store._connect
        use_broken = {"flag": True}

        def _connect_broken_once() -> sqlite3.Connection:
            if use_broken["flag"]:
                use_broken["flag"] = False
                conn = sqlite3.connect(
                    str(store.db_path),
                    timeout=5.0,
                    check_same_thread=False,
                    isolation_level=None,
                    factory=_FailCommitAndRollbackConn,
                )
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout=5000;")
                conn.execute("PRAGMA foreign_keys=ON;")
                return conn
            return orig_connect()

        monkeypatch.setattr(store, "_connect", _connect_broken_once)
        msg1 = IncomingMessage(channel="web", sender_id="u_rb", message_id="m_rb_1", text="Hi")
        sess1 = LeadSession(channel="web", sender_id="u_rb", state=LeadState.AWAITING_SERVICE)

        with pytest.raises(sqlite3.OperationalError, match="simulated COMMIT failure"):
            store.commit_turn(msg1, sess1)

        assert store._tx_depth == 0
        assert store._conn_box[0] is None

        msg2 = IncomingMessage(channel="web", sender_id="u_rb", message_id="m_rb_2", text="Hi")
        assert store.commit_turn(msg2, sess1) is True
        assert store.get_session("web", "u_rb").state == LeadState.AWAITING_SERVICE


def test_state_machine_silenced_short_circuit_spam_before_handoff_and_deferred_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import lead_bot.state_machine as sm
    from lead_bot.nlu import NLUResult

    t0 = datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 12, 26, 10, 5, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 26, 10, 10, tzinfo=timezone.utc)
    t3 = datetime(2026, 12, 26, 10, 15, tzinfo=timezone.utc)

    with LeadStore(tmp_path / "fsm_guards.db") as store:
        engine = LeadQualificationEngine(store)

        # 1. SILENCED short-circuits immediately after dedup: skips NLU and never profiles/mutates session
        engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="gdpr_user",
                message_id="g1",
                text="Need web scraping",
                received_at=t0,
            )
        )
        r_opt = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="gdpr_user",
                message_id="g2",
                text="Delete my data please",
                received_at=t1,
            )
        )
        assert r_opt.session.state == LeadState.SILENCED
        assert r_opt.session.updated_at == t0
        assert r_opt.session.service_need == "web_scraping"
        assert r_opt.session.estimated_budget_eur is None

        orig_classify = sm.classify_message

        def _forbid_nlu(*args, **kwargs):
            raise AssertionError("classify_message must not be called for SILENCED threads")

        monkeypatch.setattr(sm, "classify_message", _forbid_nlu)
        r_after_silence = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="gdpr_user",
                message_id="g3",
                text="Necesito un bot de WhatsApp urgente presupuesto 5000€",
                received_at=t2,
            )
        )
        monkeypatch.setattr(sm, "classify_message", orig_classify)

        assert r_after_silence.duplicate is False
        assert r_after_silence.reply_text is None
        assert r_after_silence.handoff is None
        assert r_after_silence.session.state == LeadState.SILENCED
        persisted_silenced = store.get_session("whatsapp", "gdpr_user")
        assert persisted_silenced.lang == "en"
        assert persisted_silenced.service_need == "web_scraping"
        assert persisted_silenced.estimated_budget_eur is None
        assert persisted_silenced.updated_at == t0
        assert store.is_duplicate("whatsapp", "g3", "gdpr_user") is True

        # 2. SPAM after HANDOFF_READY is silently dropped (reply_text=None), and HANDOFF_READY slots stay immutable
        r_qual = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="handed_lead",
                message_id="h1",
                text="Need web scraping, budget $1500",
                received_at=t1,
            )
        )
        assert r_qual.session.state == LeadState.HANDOFF_READY
        r_spam_post = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="handed_lead",
                message_id="h2",
                text="Claim free crypto airdrop now!",
                received_at=t2,
            )
        )
        assert r_spam_post.session.state == LeadState.HANDOFF_READY
        assert r_spam_post.reply_text is None
        assert r_spam_post.handoff is None

        r_followup = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="handed_lead",
                message_id="h3",
                text="Hola, quiero cambiar a bot WhatsApp urgente 9000€",
                received_at=t3,
            )
        )
        assert r_followup.session.state == LeadState.HANDOFF_READY
        assert r_followup.reply_text == sm._COPY["en"]["already_handed_off"]
        persisted_handed = store.get_session("whatsapp", "handed_lead")
        assert persisted_handed.lang == "en"
        assert persisted_handed.service_need == "web_scraping"
        assert persisted_handed.estimated_budget_eur == 1500.0
        assert persisted_handed.urgent is False
        assert persisted_handed.updated_at == t1

        # 3. Out-of-order SPAM cannot poison an active AWAITING_BUDGET lead's slots, urgency, lang, or updated_at
        r_active = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="active_lead",
                message_id="a1",
                text="Necesito scraping de datos",
                received_at=t2,
            )
        )
        assert r_active.session.state == LeadState.AWAITING_BUDGET
        assert r_active.session.lang == "es"
        assert r_active.session.estimated_budget_eur is None
        assert r_active.session.urgent is False

        monkeypatch.setattr(
            sm,
            "classify_message",
            lambda *a, **kw: NLUResult(Intent.SPAM, "en", "ecommerce_ai", 200000.0, True),
        )
        r_ooo_spam = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="active_lead",
                message_id="a2",
                text="crypto airdrop win $200k asap",
                received_at=t1,
            )
        )
        monkeypatch.setattr(sm, "classify_message", orig_classify)

        assert r_ooo_spam.intent == Intent.SPAM
        assert r_ooo_spam.reply_text is None
        assert r_ooo_spam.session.state == LeadState.AWAITING_BUDGET
        persisted_active = store.get_session("whatsapp", "active_lead")
        assert persisted_active.lang == "es"
        assert persisted_active.service_need == "web_scraping"
        assert persisted_active.estimated_budget_eur is None
        assert persisted_active.urgent is False
        assert persisted_active.updated_at == t2

        # Next benign turn does NOT auto-qualify with spammer's bogus 200k budget
        r_benign = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="active_lead",
                message_id="a3",
                text="Hola",
                received_at=t3,
            )
        )
        assert r_benign.session.state == LeadState.AWAITING_BUDGET
        assert r_benign.session.estimated_budget_eur is None
        assert r_benign.handoff is None

        # 4. SPAM_BLOCKED session ignores subsequent messages without mutating slots/lang/updated_at
        r_sp1 = engine.handle_message(
            IncomingMessage(
                channel="web",
                sender_id="spammer_1",
                message_id="sp1",
                text="Claim free crypto airdrop now!",
                received_at=t1,
            )
        )
        assert r_sp1.session.state == LeadState.SPAM_BLOCKED
        r_sp2 = engine.handle_message(
            IncomingMessage(
                channel="web",
                sender_id="spammer_1",
                message_id="sp2",
                text="Hi, need web scraping urgently $2000",
                received_at=t2,
            )
        )
        assert r_sp2.session.state == LeadState.SPAM_BLOCKED
        assert r_sp2.reply_text is None
        persisted_sp = store.get_session("web", "spammer_1")
        assert persisted_sp.service_need is None
        assert persisted_sp.estimated_budget_eur is None
        assert persisted_sp.urgent is False
        assert persisted_sp.updated_at == t1


def test_control_chars_stripped_in_validation_and_nlu_ascii_fast_path() -> None:
    from lead_bot.models import strip_invisible
    from lead_bot.nlu import _normalize, detect_language

    assert strip_invisible("hello\t\n\rworld") == "hello\t\n\rworld"
    assert strip_invisible("cr\x00ypto\x07 \x1bairdrop\x9b") == "crypto airdrop"

    for bad in ("\x00\x00", "\x1b\x1b", "\x07\x08", "\x85\x9b"):
        with pytest.raises(ValidationError):
            IncomingMessage(channel="web", sender_id=bad, message_id="m1", text="hola")
        with pytest.raises(ValidationError):
            IncomingMessage(channel="web", sender_id="u1", message_id=bad, text="hola")
        with pytest.raises(ValidationError):
            IncomingMessage(channel="web", sender_id="u1", message_id="m1", text=bad)

    cleaned_msg = IncomingMessage(channel="web", sender_id="alice\x00", message_id="m\x1b1", text="hello")
    assert cleaned_msg.sender_id == "alice"
    assert cleaned_msg.message_id == "m1"

    assert _normalize("cr\x00ypto\x07 airdrop") == "crypto airdrop"
    assert detect_language("hel\x00lo ne\x00ed", "es") == "en"
    assert extract_budget_eur("$1\x00,500") == 1500.0
    assert classify_message("cr\x00ypto airdrop").intent == Intent.SPAM
    assert classify_message("un\x00subscribe").intent == Intent.COMPLAINT_OPTOUT
    assert classify_message("un\x07subscribe").intent == Intent.COMPLAINT_OPTOUT
    assert classify_message("un\x1bsubscribe").intent == Intent.COMPLAINT_OPTOUT
    assert classify_message("un\x9bsubscribe").intent == Intent.COMPLAINT_OPTOUT
    assert classify_message("ht\x00tp://a.com ht\x00tp://b.com ht\x00tp://c.com").intent == Intent.SPAM


def test_storage_bounded_lock_deadline_legacy_migration_and_weakref_path_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import closing
    import lead_bot.storage as storage_mod

    # 1. Monotonic deadline bounds BEGIN IMMEDIATE retries (1 attempt after 5.1s busy_timeout stall, not 20x5s)
    attempts = {"count": 0}
    fake_now = {"t": 100.0}

    class _LockedConn(sqlite3.Connection):
        def execute(self, sql: str, *args, **kwargs):
            if sql.strip().upper().startswith("BEGIN IMMEDIATE"):
                attempts["count"] += 1
                fake_now["t"] += 5.1
                raise sqlite3.OperationalError("database is locked")
            return super().execute(sql, *args, **kwargs)

    monkeypatch.setattr(storage_mod.time, "monotonic", lambda: fake_now["t"])
    monkeypatch.setattr(storage_mod.time, "sleep", lambda _s: None)

    with LeadStore(tmp_path / "deadline.db") as store:
        store._drop_conn()

        def _connect_locked() -> sqlite3.Connection:
            conn = sqlite3.connect(
                str(store.db_path),
                timeout=5.0,
                check_same_thread=False,
                isolation_level=None,
                factory=_LockedConn,
            )
            conn.row_factory = sqlite3.Row
            return conn

        monkeypatch.setattr(store, "_connect", _connect_locked)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            with store.transaction():
                pass
        assert attempts["count"] == 1

    # 2. Legacy DB without sender_id column migrates cleanly
    no_sender_db = tmp_path / "legacy_no_sender.db"
    with closing(sqlite3.connect(str(no_sender_db))) as conn:
        conn.execute(
            "CREATE TABLE processed_messages ("
            "channel TEXT NOT NULL, message_id TEXT NOT NULL, received_at TEXT NOT NULL, "
            "PRIMARY KEY (channel, message_id))"
        )
        conn.execute(
            "INSERT INTO processed_messages (channel, message_id, received_at) "
            "VALUES ('whatsapp', 'old_msg_1', '2026-12-20T10:00:00+00:00')"
        )
        conn.commit()

    with LeadStore(no_sender_db) as store:
        assert store.is_duplicate("whatsapp", "old_msg_1") is True
        assert store.is_duplicate("whatsapp", "old_msg_1", "") is True

    # 3. Legacy DB with nullable sender_id containing NULL migrates cleanly via COALESCE
    null_sender_db = tmp_path / "legacy_null_sender.db"
    with closing(sqlite3.connect(str(null_sender_db))) as conn:
        conn.execute(
            "CREATE TABLE processed_messages ("
            "channel TEXT NOT NULL, message_id TEXT NOT NULL, sender_id TEXT, received_at TEXT NOT NULL, "
            "PRIMARY KEY (channel, message_id))"
        )
        conn.execute(
            "INSERT INTO processed_messages (channel, message_id, sender_id, received_at) "
            "VALUES ('telegram', 'null_1', NULL, '2026-12-20T10:00:00+00:00')"
        )
        conn.execute(
            "INSERT INTO processed_messages (channel, message_id, sender_id, received_at) "
            "VALUES ('telegram', 'real_1', 'u_real', '2026-12-20T10:01:00+00:00')"
        )
        conn.commit()

    with LeadStore(null_sender_db) as store:
        assert store.is_duplicate("telegram", "null_1", "") is True
        assert store.is_duplicate("telegram", "real_1", "u_real") is True

    # 4. _PATH_LOCKS uses weakref eviction when all LeadStore instances for a path are GC'd
    ephemeral_db = tmp_path / "ephemeral_lock.db"
    resolved_key = ephemeral_db.resolve()

    def _open_and_release() -> None:
        s1 = LeadStore(ephemeral_db)
        s2 = LeadStore(ephemeral_db)
        assert s1._lock is s2._lock
        assert resolved_key in storage_mod._PATH_LOCKS
        s1.close()
        s2.close()

    _open_and_release()
    gc.collect()
    assert resolved_key not in storage_mod._PATH_LOCKS


def test_optout_narrowed_remove_my_and_denunciar_no_false_silencing(tmp_path: Path) -> None:
    benign_shopify = classify_message("Can you automate a workflow to remove my out-of-stock Shopify items?")
    assert benign_shopify.intent == Intent.SERVICE_INQUIRY
    assert benign_shopify.intent != Intent.COMPLAINT_OPTOUT

    benign_internal = classify_message("Necesito un bot para denunciar incidencias internas")
    assert benign_internal.intent == Intent.SERVICE_INQUIRY
    assert benign_internal.service_need == "messaging_bot"

    with LeadStore(tmp_path / "no_false_silence.db") as store:
        engine = LeadQualificationEngine(store)
        turn = engine.handle_message(
            IncomingMessage(
                channel="web",
                sender_id="shopify_owner",
                message_id="sh1",
                text="Can you automate a workflow to remove my out-of-stock Shopify items?",
            )
        )
        assert turn.session.state == LeadState.AWAITING_BUDGET
        assert turn.reply_text is not None

    for optout in (
        "Please remove my data",
        "Remove my number from your list",
        "Remove my email immediately",
        "Remove my info",
        "Please remove me",
        "Os voy a denunciar",
        "Quiero denunciar spam",
        "Voy a denunciar ante la AEPD",
    ):
        assert classify_message(optout).intent == Intent.COMPLAINT_OPTOUT, repr(optout)


def test_madrid_fallback_tz_october_dst_fold_roundtrip() -> None:
    from lead_bot.state_machine import _EuropeMadridFallbackTZ

    tz = _EuropeMadridFallbackTZ()

    # 2026-10-25 00:30 UTC -> 02:30 CEST (+02:00, fold=0)
    u_before = datetime(2026, 10, 25, 0, 30, tzinfo=timezone.utc)
    local_before = u_before.astimezone(tz)
    assert (local_before.hour, local_before.minute) == (2, 30)
    assert local_before.fold == 0
    assert local_before.utcoffset() == timedelta(hours=2)
    assert local_before.tzname() == "CEST"
    assert local_before.astimezone(timezone.utc) == u_before

    # 2026-10-25 01:30 UTC -> 02:30 CET (+01:00, fold=1)
    u_after = datetime(2026, 10, 25, 1, 30, tzinfo=timezone.utc)
    local_after = u_after.astimezone(tz)
    assert (local_after.hour, local_after.minute) == (2, 30)
    assert local_after.fold == 1
    assert local_after.utcoffset() == timedelta(hours=1)
    assert local_after.tzname() == "CET"
    assert local_after.astimezone(timezone.utc) == u_after

    # 2026-10-25 02:00 UTC -> 03:00 CET (+01:00, fold=0)
    u_post = datetime(2026, 10, 25, 2, 0, tzinfo=timezone.utc)
    local_post = u_post.astimezone(tz)
    assert (local_post.hour, local_post.minute) == (3, 0)
    assert local_post.fold == 0
    assert local_post.utcoffset() == timedelta(hours=1)
    assert local_post.astimezone(timezone.utc) == u_post

    # Direct wall-clock fold disambiguation
    assert datetime(2026, 10, 25, 2, 30, tzinfo=tz, fold=0).utcoffset() == timedelta(hours=2)
    assert datetime(2026, 10, 25, 2, 30, tzinfo=tz, fold=1).utcoffset() == timedelta(hours=1)

    # Spring-forward transition (2026-03-29 01:00 UTC -> 03:00 CEST)
    u_spring_before = datetime(2026, 3, 29, 0, 59, tzinfo=timezone.utc)
    u_spring_at = datetime(2026, 3, 29, 1, 0, tzinfo=timezone.utc)
    assert u_spring_before.astimezone(tz).utcoffset() == timedelta(hours=1)
    assert u_spring_at.astimezone(tz).utcoffset() == timedelta(hours=2)
    assert u_spring_at.astimezone(tz).hour == 3
    assert u_spring_at.astimezone(tz).astimezone(timezone.utc) == u_spring_at


def test_supplementary_vs_mongolian_fvs_and_hangul_fillers_stripped(tmp_path: Path) -> None:
    invisible_chars = (
        "\U000e0100",
        "\U000e01ef",
        "\u180b",
        "\u180c",
        "\u180d",
        "\u115f",
        "\u1160",
        "\u3164",
        "\uffa0",
    )

    for ch in invisible_chars:
        with pytest.raises(ValidationError):
            IncomingMessage(channel="whatsapp", sender_id="u1", message_id="m1", text=ch)
        with pytest.raises(ValidationError):
            IncomingMessage(channel="whatsapp", sender_id=ch * 2, message_id="m1", text="hola")
        with pytest.raises(ValidationError):
            IncomingMessage(channel="whatsapp", sender_id="u1", message_id=ch * 2, text="hola")

        assert classify_message(f"un{ch}subscribe").intent == Intent.COMPLAINT_OPTOUT, repr(ch)
        assert classify_message(f"cryp{ch}to airdrop").intent == Intent.SPAM, repr(ch)

    with LeadStore(tmp_path / "vs_silence.db") as store:
        engine = LeadQualificationEngine(store)
        r_opt = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="en_opt",
                message_id="m1",
                text="Hi, please delete my data",
            )
        )
        assert r_opt.session.state == LeadState.SILENCED
        assert r_opt.reply_text is None
        assert r_opt.handoff is not None
        assert len(store.pending_handoffs()) == 1

        for idx, ch in enumerate(("\U000e0100", "\u180b", "\u3164", "\uffa0"), start=2):
            r_bypass = engine.handle_message(
                IncomingMessage(
                    channel="whatsapp",
                    sender_id=f"en_opt{ch}",
                    message_id=f"m{idx}",
                    text="Hi, need web scraping budget $2000",
                )
            )
            assert r_bypass.duplicate is False
            assert r_bypass.session.sender_id == "en_opt"
            assert r_bypass.session.state == LeadState.SILENCED
            assert r_bypass.reply_text is None
            assert r_bypass.handoff is None

        assert len(store.pending_handoffs()) == 1


def test_first_turn_english_optout_preserves_detected_lang(tmp_path: Path) -> None:
    with LeadStore(tmp_path / "optout_lang.db") as store:
        engine = LeadQualificationEngine(store)

        # Brand-new English user opting out on turn 1 gets lang="en" in session and handoff
        r_new = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="en_first_optout",
                message_id="o1",
                text="Hi, please delete my data",
            )
        )
        assert r_new.intent == Intent.COMPLAINT_OPTOUT
        assert r_new.session.state == LeadState.SILENCED
        assert r_new.session.lang == "en"
        assert r_new.reply_text is None
        assert r_new.handoff is not None
        assert r_new.handoff.reason == "complaint_optout"
        assert r_new.handoff.lang == "en"
        assert store.get_session("whatsapp", "en_first_optout").lang == "en"

        # Existing persisted Spanish session keeps its stored lang="es" even on English opt-out
        r_es = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="es_existing",
                message_id="e1",
                text="Hola, necesito scraping de datos",
            )
        )
        assert r_es.session.lang == "es"
        r_es_opt = engine.handle_message(
            IncomingMessage(
                channel="whatsapp",
                sender_id="es_existing",
                message_id="e2",
                text="Hi, please delete my data",
            )
        )
        assert r_es_opt.session.state == LeadState.SILENCED
        assert r_es_opt.session.lang == "es"
        assert r_es_opt.handoff is not None
        assert r_es_opt.handoff.lang == "es"
