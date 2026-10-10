"""Enterprise features built on top of the shared Spark graph and ALS infrastructure."""

from .platform import CitationNetworkPlatform
from .predatory_detector import PredatoryRingDetector
from .research_gap import ResearchGapDetector
from .rising_star import RisingStarPredictor
from .venue_recommender import VenueRecommender

__all__ = [
    "CitationNetworkPlatform",
    "ResearchGapDetector",
    "RisingStarPredictor",
    "PredatoryRingDetector",
    "VenueRecommender",
]
