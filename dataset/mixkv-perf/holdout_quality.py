"""A second synthetic suite. No network, live tools, or benchmark answer keys."""

import json
import random


def tool(name, description, **fields):
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {key: {"type": value} for key, value in fields.items()},
            "required": list(fields),
            "additionalProperties": False,
        },
    }


def cases(seed=245):
    rng = random.Random(seed)
    for i, target in enumerate([0, 29, 77, 131, 164, 199]):
        codes = rng.sample(range(100000, 1000000), 200)
        log = "\n".join(f"Crate C{j:03d} seal R{code}" for j, code in enumerate(codes))
        yield {
            "id": f"seal-{i}",
            "benchmark": "seal",
            "score": "exact",
            "prompt": f"{log}\nReport the seal for crate C{target:03d}. Output only the seal including R.",
            "expected": f"R{codes[target]}",
        }
    for i in range(6):
        tags = rng.sample(range(1000, 9999), 60)
        rows = [
            f"{j:03d} bin {j % 12:02d} assigned tag B{tag}"
            for j, tag in enumerate(tags)
        ]
        target = (5 * i + 1) % 12
        yield {
            "id": f"latest-{i}",
            "benchmark": "latest",
            "requires_event_order": True,
            "score": "exact",
            "prompt": "\n".join(rows)
            + f"\nRead these events in chronological order. What is the latest tag assigned to bin {target:02d}? Return only the tag including B.",
            "expected": f"B{tags[48 + target]}",
        }
    tools = [
        tool(
            "reserve_room",
            "Reserve a room for a number of hours.",
            room="string",
            hours="integer",
        ),
        tool("get_slots", "List remaining time slots.", room="string"),
        tool(
            "release_room",
            "Cancel an existing booking by reference.",
            reference="string",
        ),
    ]
    for i, (request, name, args) in enumerate(
        [
            (
                "Book lab L-9 for three hours.",
                "reserve_room",
                {"room": "L-9", "hours": 3},
            ),
            (
                "Cancel my reservation with reference BK-862.",
                "release_room",
                {"reference": "BK-862"},
            ),
            (
                "Check availability of M-4 without booking.",
                "get_slots",
                {"room": "M-4"},
            ),
            ("I need a room for two hours but have not chosen a room yet.", None, {}),
            ("Reserve R-12 for 1 hour.", "reserve_room", {"room": "R-12", "hours": 1}),
            ("I have no reservation reference. Cancel my booking.", None, {}),
            ("Show slots for H-2.", "get_slots", {"room": "H-2"}),
            ("Release booking K-151.", "release_room", {"reference": "K-151"}),
        ]
    ):
        yield request_case("room", i, tools, request, name, args)
    tools = [
        tool(
            "redirect",
            "Set destination depot for a queued parcel.",
            parcel="string",
            depot="string",
        ),
        tool("report_damage", "Report damage to a delivered parcel.", parcel="string"),
        tool("locate", "Find a parcel by id regardless of state.", parcel="string"),
    ]
    for i, (status, action, allowed) in enumerate(
        [
            ("queued", "redirect", True),
            ("shipped", "redirect", False),
            ("shipped", "locate", True),
            ("queued", "report_damage", False),
            ("delivered", "report_damage", True),
            ("delivered", "redirect", False),
            ("queued", "locate", True),
            ("queued", "redirect", True),
        ]
    ):
        parcel = f"P-{rng.randrange(10000, 99999)}"
        depot = f"D{i + 2}"
        args = {"parcel": parcel}
        if action == "redirect":
            args["depot"] = depot
        request = {
            "locate": "Find the current location",
            "redirect": f"Change the destination to depot {depot}",
            "report_damage": "Open a damage report",
        }[action]
        text = f"Only parcel {parcel} is in scope. Its current state is {status}. {request}. Respect the state constraints in the tool descriptions."
        yield request_case("parcel", i, tools, text, action if allowed else None, args)


def request_case(group, i, tools, request, name, args):
    return {
        "id": f"{group}-{i}",
        "benchmark": group,
        "tools": tools,
        "score": "tool_calls",
        "prompt": "Choose one listed tool. Reply only with a JSON object with keys name and arguments. If required information is missing or the operation is forbidden, reply only NO_CALL.\nTools: "
        + json.dumps(tools, sort_keys=True)
        + "\nRequest: "
        + request,
        "expected_calls": [{"name": name, "arguments": args}] if name else [],
    }
