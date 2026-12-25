"""Run the scorer against Pub/Sub and Redis.

Environment:
    PUBSUB_PROJECT        Google Cloud project (any name works with the emulator)
    PUBSUB_EMULATOR_HOST  set this to use the local emulator, e.g. localhost:8085
    REDIS_URL             e.g. redis://localhost:6379/0
    MODEL_PATH            default model/model.joblib

Usage:
    python -m pipeline.run_scorer                  # pull and score up to 100 messages per batch
    python -m pipeline.run_scorer --batch-size 1   # one message at a time (streaming pull)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import joblib


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batch-size", type=int, default=100,
                   help="messages pulled and scored together (1 = one at a time)")
    args = p.parse_args()

    import redis

    from pipeline.broker import ALERTS, DEAD_LETTER, SCORER_SUBSCRIPTION, PubSubBroker, pull_batches
    from pipeline.scorer import Scorer
    from pipeline.state import RedisCardStore

    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
    log = logging.getLogger("fraud.scorer")

    broker = PubSubBroker(os.environ.get("PUBSUB_PROJECT", "local-project"))
    broker.ensure()
    store = RedisCardStore(redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0")))
    bundle = joblib.load(os.environ.get("MODEL_PATH", "model/model.joblib"))
    scorer = Scorer(
        bundle, store,
        publish_alert=lambda data: broker.publish(ALERTS, data),
        publish_dead_letter=lambda data: broker.publish(DEAD_LETTER, data),
        logger=log,
    )

    def sent_at(msg):
        sent = msg.attributes.get("publish_time")
        return float(sent) if sent else None

    log.info('{"event": "scorer_started", "threshold": %s, "batch_size": %d}',
             scorer.threshold, args.batch_size)
    try:
        if args.batch_size > 1:
            path = broker.subscriber.subscription_path(broker.project, SCORER_SUBSCRIPTION)
            pull_batches(broker.subscriber, path,
                         lambda batch: scorer.handle_batch([(m.data, sent_at(m)) for m in batch]),
                         batch_size=args.batch_size, log=log)
        else:
            future = broker.subscribe(SCORER_SUBSCRIPTION, lambda m: scorer.handle(m.data, sent_at(m)))
            future.result()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
