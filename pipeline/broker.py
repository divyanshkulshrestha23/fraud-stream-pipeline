"""Message transport: Google Cloud Pub/Sub, or an in-memory stand-in for tests.

Topics used by the pipeline:
    transactions   raw transaction messages (published by the replayer)
    alerts         fraud alerts (published by the scorer)
    dead-letter    messages that could not be parsed, with the reason

The Pub/Sub client libraries talk to the local emulator automatically when
PUBSUB_EMULATOR_HOST is set (Docker Compose sets it), so the same code runs
locally at no cost and against real Pub/Sub.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

TRANSACTIONS = "transactions"
ALERTS = "alerts"
DEAD_LETTER = "dead-letter"
SCORER_SUBSCRIPTION = "scorer"


@dataclass
class Message:
    data: bytes
    attributes: dict = field(default_factory=dict)
    delivery_attempt: int = 1


class InMemoryBroker:
    """At-least-once queue per topic, for tests and quick local runs.

    `deliver` hands each message to a handler; if the handler raises, the
    message is put back and delivered again later, like a Pub/Sub nack.
    """

    def __init__(self, clock=time.time):
        self.queues: dict[str, deque[Message]] = defaultdict(deque)
        self.clock = clock

    def publish(self, topic: str, data: bytes, **attributes) -> None:
        attributes.setdefault("publish_time", repr(self.clock()))
        self.queues[topic].append(Message(data, dict(attributes)))

    def drain(self, topic: str) -> list[Message]:
        out = list(self.queues[topic])
        self.queues[topic].clear()
        return out

    def deliver(self, topic: str, handler, max_attempts: int = 5) -> int:
        """Deliver every queued message. Returns how many were acknowledged."""
        acked = 0
        queue = self.queues[topic]
        while queue:
            msg = queue.popleft()
            try:
                handler(msg)
                acked += 1
            except Exception:
                if msg.delivery_attempt >= max_attempts:
                    raise
                msg.delivery_attempt += 1
                queue.append(msg)  # nacked: redelivered later
        return acked

    def deliver_batches(self, topic: str, handler, batch_size: int = 100, max_attempts: int = 5) -> int:
        """Like `deliver`, but hands up to `batch_size` messages at a time to
        `handler(list[Message])`. If it raises, the whole batch is put back."""
        acked = 0
        queue = self.queues[topic]
        while queue:
            batch = [queue.popleft() for _ in range(min(batch_size, len(queue)))]
            try:
                handler(batch)
                acked += len(batch)
            except Exception:
                if max(m.delivery_attempt for m in batch) >= max_attempts:
                    raise
                for msg in batch:
                    msg.delivery_attempt += 1
                    queue.append(msg)
        return acked


class PubSubBroker:
    """Thin wrapper over google-cloud-pubsub."""

    def __init__(self, project: str):
        from google.cloud import pubsub_v1

        self.project = project
        self.publisher = pubsub_v1.PublisherClient()
        self.subscriber = pubsub_v1.SubscriberClient()

    def topic_path(self, topic: str) -> str:
        return self.publisher.topic_path(self.project, topic)

    def publish(self, topic: str, data: bytes, **attributes) -> None:
        attributes.setdefault("publish_time", repr(time.time()))
        # Wait for the server to accept it, so a failure raises here and the
        # incoming message is not acknowledged.
        self.publisher.publish(self.topic_path(topic), data, **attributes).result(timeout=30)

    def ensure(self, topics=(TRANSACTIONS, ALERTS, DEAD_LETTER),
               subscriptions=((SCORER_SUBSCRIPTION, TRANSACTIONS), ("alerts-reader", ALERTS),
                              ("dead-letter-reader", DEAD_LETTER))) -> None:
        """Create topics and subscriptions if they do not exist (for the emulator)."""
        from google.api_core.exceptions import AlreadyExists

        for topic in topics:
            try:
                self.publisher.create_topic(name=self.topic_path(topic))
            except AlreadyExists:
                pass
        for sub, topic in subscriptions:
            try:
                self.subscriber.create_subscription(
                    name=self.subscriber.subscription_path(self.project, sub),
                    topic=self.topic_path(topic),
                    ack_deadline_seconds=30,
                )
            except AlreadyExists:
                pass

    def subscribe(self, subscription: str, handler, max_messages: int = 100):
        """Stream messages to `handler(Message)`. Ack on success, nack on any exception."""
        from google.cloud import pubsub_v1

        path = self.subscriber.subscription_path(self.project, subscription)
        flow = pubsub_v1.types.FlowControl(max_messages=max_messages)
        return self.subscriber.subscribe(path, callback=ack_after(handler), flow_control=flow)


def pull_batches(subscriber, subscription_path: str, handler, batch_size: int = 100,
                 timeout: float = 10.0, stop=lambda: False, log=None) -> None:
    """Pull up to `batch_size` messages at a time and pass them to `handler(list[Message])`.

    The whole batch is acknowledged after the handler succeeds. If it raises, every
    message in the batch is nacked (ack deadline set to 0) and redelivered, and the
    loop carries on. `subscriber` is a pubsub_v1.SubscriberClient.
    """
    from google.api_core.exceptions import DeadlineExceeded

    while not stop():
        try:
            response = subscriber.pull(subscription=subscription_path, max_messages=batch_size,
                                       timeout=timeout)
        except DeadlineExceeded:
            continue  # nothing arrived within the timeout
        received = list(response.received_messages)
        if not received:
            continue
        ack_ids = [r.ack_id for r in received]
        batch = [Message(r.message.data, dict(r.message.attributes or {}), r.delivery_attempt or 1)
                 for r in received]
        try:
            handler(batch)
        except Exception as exc:
            subscriber.modify_ack_deadline(subscription=subscription_path, ack_ids=ack_ids,
                                           ack_deadline_seconds=0)
            if log:
                log.error('{"event": "batch_failed", "messages": %d, "error": "%s"}',
                          len(batch), type(exc).__name__)
            continue
        subscriber.acknowledge(subscription=subscription_path, ack_ids=ack_ids)


def ack_after(handler):
    """Wrap a handler for Pub/Sub: acknowledge only after it succeeds, nack if it raises.

    A nacked message is redelivered, which is safe because the scorer is idempotent.
    """

    def callback(pubsub_message):
        msg = Message(pubsub_message.data, dict(pubsub_message.attributes or {}),
                      pubsub_message.delivery_attempt or 1)
        try:
            handler(msg)
        except Exception:
            pubsub_message.nack()
            raise
        pubsub_message.ack()

    return callback
