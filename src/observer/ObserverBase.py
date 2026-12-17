"""Synchronous extraction and validation at a point chosen by the caller."""
from abc import ABC, abstractmethod


class ObserverBase(ABC):
    """Provide one observation per call and leave storage to the caller."""

    def observe(self, *args, **kwargs):
        """Validate the extracted values before exposing them to a consumer.

        Both steps run in the caller's simulation step. A validation failure
        propagates immediately so the caller cannot use a partial observation.
        """
        observation = self.extract(*args, **kwargs)
        self.validate(observation)
        return observation

    @abstractmethod
    def extract(self, *args, **kwargs):
        """Read the source without modifying it and detach any mutable fields."""

    @abstractmethod
    def validate(self, observation):
        """Check the relationships between fields and raise on invalid data."""
