"""Financial return calculator for crop recommendations.

Calculates expected returns, production costs, and net profits using
MSP (Minimum Support Price) data and crop-specific cultivation costs.
"""

from typing import Any, Dict, Optional


# MSP 2024-25 data from PRD (Rs per quintal)
MSP_2024_25 = {
    # Kharif Crops (Rs/quintal)
    "Paddy (Common)": 2300,
    "Paddy (Grade A)": 2320,
    "Jowar (Hybrid)": 3250,
    "Jowar (Maldandi)": 3300,
    "Bajra": 2625,
    "Maize": 2225,
    "Ragi": 4290,
    "Tur (Arhar)": 7550,
    "Moong": 8682,
    "Urad": 7400,
    "Cotton (Medium)": 7121,
    "Cotton (Long)": 7521,
    "Groundnut": 6377,
    "Sunflower": 7280,
    "Soybean (Yellow)": 4892,
    "Sesamum": 8635,
    "Niger Seed": 8717,
    # Rabi Crops
    "Wheat": 2275,
    "Barley": 1980,
    "Gram": 5650,
    "Masur (Lentil)": 6700,
    "Rapeseed/Mustard": 5950,
    "Safflower": 5940,
    # Commercial
    "Sugarcane": 340,  # Rs/quintal (FRP)
}

# Crop production costs (Rs per acre) - approximate values
CROP_PRODUCTION_COSTS = {
    "Rice": 25000,
    "Wheat": 22000,
    "Maize": 20000,
    "Cotton": 35000,
    "Sugarcane": 40000,
    "Groundnut": 28000,
    "Soybean": 24000,
    "Pulses": 26000,
    "default": 25000,
}

# Market prices per quintal (Rs) - fallback when MSP not available
MARKET_PRICES = {
    "Rice": 2200,
    "Wheat": 2100,
    "Maize": 2000,
    "Cotton": 6500,
    "Sugarcane": 320,
    "Groundnut": 6000,
    "Soybean": 4500,
    "Pulses": 7000,
    "Vegetables": 3000,
    "Fruits": 4000,
    "default": 2500,
}


def get_msp_price(crop: str) -> Optional[float]:
    """Get MSP price for a crop.

    Args:
        crop: Crop name.

    Returns:
        MSP price in Rs per quintal, or None if not available.
    """
    # Direct match
    if crop in MSP_2024_25:
        return float(MSP_2024_25[crop])

    # Try fuzzy match
    crop_lower = crop.lower()
    for msp_crop, price in MSP_2024_25.items():
        if crop_lower in msp_crop.lower() or msp_crop.lower() in crop_lower:
            return float(price)

    return None


def get_market_price(crop: str) -> float:
    """Get market price for a crop.

    Args:
        crop: Crop name.

    Returns:
        Market price in Rs per quintal.
    """
    # Direct match
    if crop in MARKET_PRICES:
        return float(MARKET_PRICES[crop])

    # Try fuzzy match
    crop_lower = crop.lower()
    for market_crop, price in MARKET_PRICES.items():
        if crop_lower in market_crop.lower() or market_crop.lower() in crop_lower:
            return float(price)

    # Fallback to MSP or default
    msp = get_msp_price(crop)
    if msp:
        return msp * 0.95  # Market typically slightly below MSP

    return float(MARKET_PRICES["default"])


def get_production_cost(crop: str) -> float:
    """Get production cost per acre for a crop.

    Args:
        crop: Crop name.

    Returns:
        Production cost in Rs per acre.
    """
    # Direct match
    if crop in CROP_PRODUCTION_COSTS:
        return float(CROP_PRODUCTION_COSTS[crop])

    # Try fuzzy match
    crop_lower = crop.lower()
    for cost_crop, cost in CROP_PRODUCTION_COSTS.items():
        if crop_lower in cost_crop.lower() or cost_crop.lower() in crop_lower:
            return float(cost)

    return float(CROP_PRODUCTION_COSTS["default"])


def calculate_expected_return(
    crop: str,
    expected_yield_tonnes_per_hectare: float,
    area_acres: float,
    market_price_per_quintal: Optional[float] = None,
) -> Dict[str, Any]:
    """Calculate expected financial return for a crop.

    Formula:
    - Gross Revenue = Yield (quintals/acre) × Market Price (₹/quintal)
    - Production Cost = Area × Cost per acre (crop-specific)
    - Net Return = Gross Revenue - Production Cost

    Args:
        crop: Crop name.
        expected_yield_tonnes_per_hectare: Expected yield in tonnes/hectare.
        area_acres: Land area in acres.
        market_price_per_quintal: Optional override for market price (Rs/quintal).
            If not provided, uses MSP or estimated market price.

    Returns:
        Dictionary containing:
        - expected_return_per_acre: float (₹/acre)
        - expected_return_total: float (₹ for total area)
        - gross_revenue_per_acre: float
        - production_cost_per_acre: float
        - market_price_per_quintal: float
        - confidence_range: [min, max] (±20% range)
        - msp_price: Optional[float] (MSP if available)
        - msp_eligible: bool
    """
    # Convert yield: tonnes/hectare → quintals/acre
    # 1 hectare = 2.471 acres, 1 tonne = 10 quintals
    yield_quintals_per_acre = expected_yield_tonnes_per_hectare * 10 / 2.471

    # Get prices
    msp_price = get_msp_price(crop)
    if market_price_per_quintal:
        price_per_quintal = market_price_per_quintal
    elif msp_price:
        price_per_quintal = msp_price
    else:
        price_per_quintal = get_market_price(crop)

    # Get production cost
    production_cost_per_acre = get_production_cost(crop)

    # Calculate returns
    gross_revenue_per_acre = yield_quintals_per_acre * price_per_quintal
    net_return_per_acre = gross_revenue_per_acre - production_cost_per_acre

    # Calculate for total area
    net_return_total = net_return_per_acre * area_acres

    # Confidence range (±20% for yield uncertainty)
    min_return = net_return_total * 0.8
    max_return = net_return_total * 1.2

    return {
        "expected_return_per_acre": round(net_return_per_acre, 2),
        "expected_return_total": round(net_return_total, 2),
        "gross_revenue_per_acre": round(gross_revenue_per_acre, 2),
        "production_cost_per_acre": round(production_cost_per_acre, 2),
        "market_price_per_quintal": round(price_per_quintal, 2),
        "confidence_range": [round(min_return, 2), round(max_return, 2)],
        "msp_price": msp_price,
        "msp_eligible": msp_price is not None,
    }


def format_return_range(min_return: float, max_return: float) -> str:
    """Format return range as a human-readable string.

    Args:
        min_return: Minimum return amount.
        max_return: Maximum return amount.

    Returns:
        Formatted string like "₹45,000 - ₹52,000".
    """

    def format_inr(amount: float) -> str:
        """Format amount in Indian Rupees with commas."""
        if amount >= 100000:
            return f"₹{amount / 100000:.2f}L"
        else:
            return f"₹{amount:,.0f}"

    return f"{format_inr(min_return)} - {format_inr(max_return)}"


def get_crop_category(crop: str) -> str:
    """Get category of crop for PMFBY premium calculation.

    Args:
        crop: Crop name.

    Returns:
        Category: 'Kharif', 'Rabi', 'Commercial', or 'Horticultural'.
    """
    kharif_crops = [
        "rice",
        "paddy",
        "maize",
        "cotton",
        "soybean",
        "groundnut",
        "bajra",
        "jowar",
        "ragi",
        "tur",
        "moong",
        "urad",
    ]
    rabi_crops = [
        "wheat",
        "barley",
        "gram",
        "masur",
        "lentil",
        "rapeseed",
        "mustard",
        "safflower",
    ]
    horticultural_crops = ["vegetables", "fruits", "tomato", "onion", "potato"]

    crop_lower = crop.lower()

    for kharif in kharif_crops:
        if kharif in crop_lower:
            return "Kharif"

    for rabi in rabi_crops:
        if rabi in crop_lower:
            return "Rabi"

    for horti in horticultural_crops:
        if horti in crop_lower:
            return "Horticultural"

    return "Commercial"


# PMFBY premium rates by season
PMFBY_PREMIUM_RATES = {
    "Kharif": 0.02,  # 2% of sum insured
    "Rabi": 0.015,  # 1.5%
    "Commercial": 0.05,  # 5%
    "Horticultural": 0.05,  # 5%
}

# Default sum insured per acre (Rs)
DEFAULT_SUM_INSURED_PER_ACRE = 50000


def calculate_pmfby_premium(
    crop: str,
    season: str,
    area_acres: float,
    sum_insured_per_acre: Optional[float] = None,
) -> Dict[str, Any]:
    """Calculate PMFBY insurance premium.

    Args:
        crop: Crop name.
        season: Kharif/Rabi/Commercial (used to determine category).
        area_acres: Total land area in acres.
        sum_insured_per_acre: Insurance coverage amount per acre (default: 50000).

    Returns:
        Dictionary containing:
        - eligible: bool
        - premium_farmer: float (Amount farmer pays)
        - premium_government: float (Government subsidy)
        - sum_insured: float (Total coverage)
        - coverage: str (Description of coverage)
        - premium_rate: float
        - premium_per_acre: float
    """
    crop_category = get_crop_category(crop)
    premium_rate = PMFBY_PREMIUM_RATES.get(crop_category, 0.02)

    if sum_insured_per_acre is None:
        sum_insured_per_acre = DEFAULT_SUM_INSURED_PER_ACRE

    total_sum_insured = sum_insured_per_acre * area_acres
    farmer_premium = total_sum_insured * premium_rate

    # Actuarial rate assumption (what the insurance actually costs)
    actuarial_rate = 0.10
    govt_subsidy = total_sum_insured * (actuarial_rate - premium_rate)

    # Premium per acre
    premium_per_acre = sum_insured_per_acre * premium_rate

    return {
        "eligible": True,
        "premium_farmer": round(farmer_premium, 2),
        "premium_government": round(govt_subsidy, 2),
        "sum_insured": round(total_sum_insured, 2),
        "coverage": "Yield loss, prevented sowing, post-harvest losses",
        "premium_rate": premium_rate,
        "premium_per_acre": round(premium_per_acre, 2),
    }


def get_msp_support(
    crop: str,
    expected_yield_tonnes_per_hectare: float,
    area_hectares: float,
) -> Dict[str, Any]:
    """Get MSP eligibility and guaranteed income details.

    Args:
        crop: Crop name.
        expected_yield_tonnes_per_hectare: Expected yield in tonnes/hectare.
        area_hectares: Land area in hectares.

    Returns:
        Dictionary containing MSP details or eligibility status.
    """
    msp_per_quintal = get_msp_price(crop)

    if msp_per_quintal is None:
        return {
            "eligible": False,
            "reason": "Crop not covered under MSP",
        }

    # Calculate guaranteed income
    # Convert yield to quintals for the area
    total_yield_tonnes = expected_yield_tonnes_per_hectare * area_hectares
    total_yield_quintals = total_yield_tonnes * 10
    msp_guaranteed_income = total_yield_quintals * msp_per_quintal

    return {
        "eligible": True,
        "msp_price": msp_per_quintal,
        "guaranteed_income": round(msp_guaranteed_income, 2),
        "procurement_agency": "FCI or State Procurement Agency",
        "procurement_probability": "High for cereals, Medium for pulses/oilseeds",
    }


def get_pm_kisan_benefit() -> Dict[str, Any]:
    """Get PM-KISAN direct income support details.

    Returns:
        Dictionary with PM-KISAN scheme details.
    """
    return {
        "scheme": "PM-KISAN",
        "benefit_amount": 6000,  # ₹6,000/year
        "installments": "₹2,000 × 3 installments",
        "restriction": "All landholding farmers eligible",
        "auto_credit": True,
    }


# NFSM eligible crops
NFSM_ELIGIBLE_CROPS = ["Rice", "Wheat", "Pulses", "Coarse Cereals", "Paddy"]


def get_nfsm_subsidy(crop: str, area_acres: float) -> Dict[str, Any]:
    """Get NFSM subsidy information.

    Args:
        crop: Crop name.
        area_acres: Land area in acres.

    Returns:
        Dictionary with NFSM subsidy details.
    """
    crop_lower = crop.lower()
    is_eligible = any(
        nfsm.lower() in crop_lower or crop_lower in nfsm.lower()
        for nfsm in NFSM_ELIGIBLE_CROPS
    )

    if is_eligible:
        return {
            "eligible": True,
            "subsidy_percentage": 0.5,  # 50%
            "benefits": ["Seeds subsidy", "Fertilizers subsidy", "Farm machinery"],
            "estimated_saving": round(5000 * area_acres, 2),  # ₹5,000/acre
        }

    return {"eligible": False}


def get_rkvy_support() -> Dict[str, Any]:
    """Get RKVY infrastructure support details.

    Returns:
        Dictionary with RKVY scheme details.
    """
    return {
        "scheme": "RKVY",
        "applicable_to": "All crops",
        "benefits": [
            "Irrigation infrastructure subsidy",
            "Storage facility support",
            "Market linkage assistance",
        ],
        "implementation": "State-specific",
    }
