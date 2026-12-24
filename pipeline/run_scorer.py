"""Run the scorer against Pub/Sub and Redis.

Environment:
    PUBSUB_PROJECT        Google Cloud project (any name works with the emulator)
    PUBSUB_EMULATOR_HOST  set this to use the local emulator, e.g. localhost:8085
    REDIS_URL             e.g. redis://localhost:6379/0
    MODEL_PATH            default model/model.joblib

Usage: python -m pipeline.run_scorer
"""

from __future__ import annotations

import logging
import os
import sys

import joblib


def main() -> None:
    import redis

    from pipeline.broker import ALERTS, DEAD_LETTER, SCORER_SUBSCRIPTION, PubSubBroker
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

    def handle(msg):
        sent = msg.attributes.get("publish_time")
        scorer.handle(msg.data, publish_time=float(sent) if sent else None)

    log.info('{"event": "scorer_started", "threshold": %s}', scorer.threshold)
    future = broker.subscribe(SCORER_SUBSCRIPTION, handle)
    try:
        future.result()
    except KeyboardInterrupt:
        future.cancel()


if __name__ == "__main__":
    main()
