"""Print what has arrived on the alerts or dead-letter topic, then exit.

Usage: python -m pipeline.read_topic alerts|dead-letter [--max 100]
"""

from __future__ import annotations

import argparse
import os

SUBSCRIPTIONS = {"alerts": "alerts-reader", "dead-letter": "dead-letter-reader"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("topic", choices=sorted(SUBSCRIPTIONS))
    p.add_argument("--max", type=int, default=100)
    args = p.parse_args()

    from pipeline.broker import PubSubBroker

    broker = PubSubBroker(os.environ.get("PUBSUB_PROJECT", "local-project"))
    broker.ensure()
    path = broker.subscriber.subscription_path(broker.project, SUBSCRIPTIONS[args.topic])
    response = broker.subscriber.pull(subscription=path, max_messages=args.max, timeout=10)
    for received in response.received_messages:
        print(received.message.data.decode())
    if response.received_messages:
        broker.subscriber.acknowledge(subscription=path,
                                      ack_ids=[m.ack_id for m in response.received_messages])
    print(f"{len(response.received_messages)} message(s)")


if __name__ == "__main__":
    main()
