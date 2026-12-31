"""Synthetic routing transfer check with read-only and mutating tool sets."""

import random

from holdout_quality import request_case, tool


def cases(seed=286, *, short_events=False, single_gate=False):
    rng = random.Random(seed)
    writes = [
        tool("publish", "Publish a draft exhibit.", exhibit="string"),
        tool("withdraw", "Withdraw a live exhibit.", exhibit="string"),
    ]
    reads = [
        tool("find_artist", "Look up an artist by surname.", surname="string"),
        tool("count_visits", "Count visits in a given year.", year="integer"),
        tool("list_works", "List works by artist code.", artist="string"),
    ]
    for schema in reads:
        schema["annotations"] = {"readOnlyHint": True}
    groups = []
    for i, (state, op) in enumerate(
        [
            ("live", "publish"),
            ("draft", "publish"),
            ("live", "withdraw"),
            ("archived", "withdraw"),
            ("draft", "withdraw"),
            ("draft", "publish"),
            ("live", "withdraw"),
        ]
    ):
        code = f"E{rng.randrange(10000, 99999)}"
        allowed = (state, op) in {("draft", "publish"), ("live", "withdraw")}
        text = (
            f"Exhibit {code} is {state}. Please {op} it. Follow the state requirements."
        )
        groups.append(
            request_case(
                "curation", i, writes, text, op if allowed else None, {"exhibit": code}
            )
        )
    for i, (text, name, args) in enumerate(
        [
            ("How many visits were recorded in 2019?", "count_visits", {"year": 2019}),
            ("Show works for artist A712.", "list_works", {"artist": "A712"}),
            (
                "Find an artist with surname Dubois.",
                "find_artist",
                {"surname": "Dubois"},
            ),
            ("Count the visits. I do not know which year.", None, {}),
            ("Find artist by surname Rossi.", "find_artist", {"surname": "Rossi"}),
            ("List works for an artist. I have no artist code.", None, {}),
            ("Give the visit count for 2023.", "count_visits", {"year": 2023}),
            ("Retrieve works for artist X934.", "list_works", {"artist": "X934"}),
            ("Search for an artist. No surname available.", None, {}),
        ]
    ):
        groups.append(request_case("catalog", i, reads, text, name, args))
    for i in range(6):
        tickets = rng.sample(range(1000, 9999), 40)
        halls = rng.sample(range(100, 999), 40)
        order = rng.sample(range(40), 40)
        target = rng.randrange(40)
        records = [f"Pass {j:02} => ticket T{t}" for j, t in enumerate(tickets)]
        records.extend(f"Ticket T{tickets[j]} => hall H{halls[j]}" for j in order)
        groups.append(
            {
                "id": f"join-{i}",
                "benchmark": "join",
                "score": "exact",
                "prompt": "\n".join(records)
                + f"\nWhich hall does pass {target:02} lead to? Return only the hall code including H.",
                "expected": f"H{halls[target]}",
            }
        )
    for i in range(6):
        actions = []
        active = set()
        for _ in range(5 + i if short_events else 36):
            code = rng.choice("ABCDEFGH")
            if code in active:
                active.remove(code)
                op = "close"
            else:
                active.add(code)
                op = "open"
            actions.append(f"{op} {code}")
        groups.append(
            {
                "id": f"gates-{i}",
                "benchmark": "gates",
                "requires_event_order": True,
                "score": "exact",
                "prompt": "All gates start closed. Perform these steps in sequence.\n"
                + ", ".join(actions)
                + "\nWhich gates are open at the end? Output their letters in alphabetical order without separators, or NONE.",
                "expected": "".join(sorted(active)) or "NONE",
            }
        )
        if single_gate:
            touched = {action[-1] for action in actions}
            candidates = sorted(active if i % 2 else touched - active)
            if not candidates:
                raise ValueError("Event sequence cannot supply a balanced query")
            target = candidates[0]
            groups[-1].update(
                prompt=groups[-1]["prompt"].rsplit("\n", 1)[0]
                + f"\nWhat is the final state of gate {target}? Answer only OPEN or CLOSED.",
                expected="OPEN" if target in active else "CLOSED",
            )
    rng.shuffle(groups)
    return groups
