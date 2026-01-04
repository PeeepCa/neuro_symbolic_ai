"""Tests for Face Analyzer."""

import pytest
import numpy as np
from mcp_server.optician.face_analyzer import FaceAnalyzer

def test_shape_classification():
    analyzer = FaceAnalyzer()
    
    # Square: Wide jaw
    assert analyzer._classify_shape(1.0, 0.95) == "Square"
    
    # Round: Wide face, normal jaw
    assert analyzer._classify_shape(0.9, 0.8) == "Round"
    
    # Heart: Narrow jaw
    assert analyzer._classify_shape(0.8, 0.7) == "Heart"
    
    # Oval: Balanced
    assert analyzer._classify_shape(0.7, 0.84) == "Oval"

def test_recommendations():
    analyzer = FaceAnalyzer()
    
    recs = analyzer._get_recommendations("Square")
    assert "Round" in recs["best_styles"]
    assert "Square" in recs["avoid"]
    
    recs = analyzer._get_recommendations("Round")
    assert "Rectangular" in recs["best_styles"]
