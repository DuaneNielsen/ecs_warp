"""
Bouncing Balls - Asset Definitions

Defines the visual assets (spheres for balls, boxes for walls).
"""

from typing import Dict, Tuple
from core import AssetLibrary


def create_ball_assets(
    library: AssetLibrary,
    radii: Tuple[float, ...] = (4.0, 6.0, 8.0, 10.0),
) -> Dict[float, int]:
    """
    Create sphere assets for balls.

    Args:
        library: AssetLibrary to register assets with
        radii: Tuple of ball radii to create assets for

    Returns:
        Dict mapping radius -> asset_id
    """
    ball_assets = {}
    for radius in radii:
        asset = library.create_sphere(f"ball_r{radius}", radius=radius)
        ball_assets[radius] = asset.id
    return ball_assets


def create_wall_instance_asset(
    library: AssetLibrary,
    name: str,
    extents: Tuple[float, float, float],
) -> int:
    """
    Create a box asset for a specific wall instance.

    Args:
        library: AssetLibrary to register asset with
        name: Unique name for this wall asset
        extents: Half-extents (width, height, depth) in physics units

    Returns:
        Asset ID
    """
    asset = library.create_box(name, extents=extents)
    return asset.id
