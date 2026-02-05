"""Government schemes integration module for agricultural crop recommendations.

Maps crops to applicable government subsidy programs and calculates benefit amounts
for NFSM (National Food Security Mission), PM-KISAN, and RKVY schemes.
"""

from typing import Dict, List, Optional, TypedDict, Union
from dataclasses import dataclass


@dataclass
class SchemeBenefit:
    scheme_name: str
    benefit_type: str
    estimated_amount: float
    unit: str
    description: str
    eligibility_status: str
    application_process: str
    documents_required: List[str]


@dataclass
class SchemeEligibility:
    eligible: bool
    scheme_code: str
    scheme_name: str
    category: str
    max_benefit_amount: float
    benefit_unit: str
    eligibility_criteria: List[str]
    benefit_details: str
    application_deadline: Optional[str] = None


class GovernmentSchemesResult(TypedDict):
    crop: str
    area_acres: float
    applicable_schemes: List[SchemeEligibility]
    total_potential_benefits: float
    priority_recommendations: List[str]


NFSM_CROPS = {
    "rice",
    "wheat",
    "pulses",
    "coarse_cereals",
    "nutri_cereals",
    "paddy",
    "maize",
    "jowar",
    "bajra",
    "ragi",
    "barley",
}

NFSM_PULSE_CROPS = {"tur", "moong", "urad", "lentil", "gram", "peas", "chickpea"}

OILSEED_CROPS = {
    "groundnut",
    "mustard",
    "rapeseed",
    "sunflower",
    "soybean",
    "sesame",
    "safflower",
    "nigerseed",
    "castor",
}

CASH_CROPS = {"cotton", "sugarcane", "jute", "tobacco"}

VEGETABLE_CROPS = {
    "potato",
    "tomato",
    "onion",
    "brinjal",
    "okra",
    "cabbage",
    "cauliflower",
    "spinach",
    "carrot",
    "radish",
}


def _normalize_crop_name(crop: str) -> str:
    crop_lower = crop.lower().strip()
    mappings = {
        "paddy": "rice",
        "groundnuts": "groundnut",
        "soybeans": "soybean",
        "chickpeas": "chickpea",
        "tur dal": "tur",
        "moong dal": "moong",
        "urad dal": "urad",
        "mustard seeds": "mustard",
    }
    return mappings.get(crop_lower, crop_lower)


def _check_nfsm_eligibility(crop: str) -> Optional[SchemeEligibility]:
    normalized = _normalize_crop_name(crop)

    if normalized in NFSM_CROPS or normalized in NFSM_PULSE_CROPS:
        if normalized in NFSM_PULSE_CROPS or normalized in {"tur", "moong", "urad"}:
            category = "NFSM-Pulses"
            max_benefit = 10000
            benefit_details = (
                "₹10,000/hectare for cluster demonstrations, "
                "seed production, and farm machinery"
            )
        elif normalized in {"ragi", "jowar", "bajra", "barley", "maize"}:
            category = "NFSM-Coarse Cereals"
            max_benefit = 8000
            benefit_details = (
                "₹8,000/hectare for seed distribution, "
                "micronutrients, and crop demonstrations"
            )
        else:
            category = "NFSM-Rice/Wheat"
            max_benefit = 6000
            benefit_details = (
                "₹6,000/hectare for improved seeds, "
                "micronutrients, and plant protection"
            )

        return SchemeEligibility(
            eligible=True,
            scheme_code="NFSM",
            scheme_name="National Food Security Mission",
            category=category,
            max_benefit_amount=max_benefit,
            benefit_unit="per hectare",
            eligibility_criteria=[
                "Farmers cultivating eligible crops (Rice, Wheat, Pulses, Coarse Cereals)",
                "Registered with local agriculture department",
                "Adoption of recommended package of practices",
            ],
            benefit_details=benefit_details,
            application_deadline="Ongoing (Kharif/Rabi season)",
        )
    return None


def _check_pm_kisan_eligibility() -> SchemeEligibility:
    return SchemeEligibility(
        eligible=True,
        scheme_code="PM-KISAN",
        scheme_name="Pradhan Mantri Kisan Samman Nidhi",
        category="Direct Income Support",
        max_benefit_amount=6000,
        benefit_unit="per year",
        eligibility_criteria=[
            "Small and marginal farmers with landholding",
            "Aadhaar linked to bank account",
            "Not receiving benefits from other pension schemes",
            "Not holding constitutional posts",
        ],
        benefit_details=(
            "₹6,000 per year in three installments of ₹2,000 each "
            "directly transferred to bank account"
        ),
        application_deadline="Ongoing",
    )


def _check_rkvy_eligibility(crop: str) -> Optional[SchemeEligibility]:
    normalized = _normalize_crop_name(crop)

    if normalized in CASH_CROPS or normalized in OILSEED_CROPS:
        return SchemeEligibility(
            eligible=True,
            scheme_code="RKVY",
            scheme_name="Rashtriya Krishi Vikas Yojana",
            category="State-Defined Agriculture Development",
            max_benefit_amount=50000,
            benefit_unit="per project",
            eligibility_criteria=[
                "State-specific eligibility criteria apply",
                "Project-based approach for agriculture development",
                "Focus on innovative farming practices",
            ],
            benefit_details=(
                "Financial assistance for farm mechanization, "
                "post-harvest infrastructure, and market linkages. "
                "Amount varies by state and project type."
            ),
            application_deadline="State-specific timelines",
        )
    return None


def _check_pmfby_eligibility(crop: str) -> SchemeEligibility:
    return SchemeEligibility(
        eligible=True,
        scheme_code="PMFBY",
        scheme_name="Pradhan Mantri Fasal Bima Yojana",
        category="Crop Insurance",
        max_benefit_amount=0,
        benefit_unit="insured amount",
        eligibility_criteria=[
            "All farmers growing notified crops in notified areas",
            "Loanee farmers compulsorily covered",
            "Non-loanee farmers can enroll voluntarily",
        ],
        benefit_details=(
            "Comprehensive crop insurance covering yield losses "
            "due to natural calamities, pests, and diseases. "
            "Premium: 1.5-2% for Kharif, 1.5% for Rabi."
        ),
        application_deadline="Before sowing season",
    )


def _check_smam_eligibility() -> SchemeEligibility:
    return SchemeEligibility(
        eligible=True,
        scheme_code="SMAM",
        scheme_name="Sub-Mission on Agricultural Mechanization",
        category="Farm Machinery Subsidy",
        max_benefit_amount=150000,
        benefit_unit="per machine",
        eligibility_criteria=[
            "Individual farmers and cooperative societies",
            "Purchase of approved agricultural machinery",
            "Valid driving license for self-propelled machines",
        ],
        benefit_details=(
            "40-50% subsidy on cost of agricultural machinery "
            "including tractors, harvesters, and irrigation equipment"
        ),
        application_deadline="Ongoing",
    )


def _check_soil_health_card_eligibility() -> SchemeEligibility:
    return SchemeEligibility(
        eligible=True,
        scheme_code="SHC",
        scheme_name="Soil Health Card Scheme",
        category="Soil Testing & Nutrient Management",
        max_benefit_amount=0,
        benefit_unit="free service",
        eligibility_criteria=[
            "All farmers are eligible",
            "Soil samples collected from farm",
            "Recommendations valid for 3 years",
        ],
        benefit_details=(
            "Free soil testing with detailed report on nutrient status "
            "and customized fertilizer recommendations"
        ),
        application_deadline="Ongoing (3-year cycle)",
    )


def get_schemes_for_crop(
    crop: str,
    area_acres: float,
    farmer_type: str = "small",
    state: Optional[str] = None,
) -> GovernmentSchemesResult:
    applicable_schemes = []
    total_benefits = 0.0
    recommendations = []

    nfsm = _check_nfsm_eligibility(crop)
    if nfsm:
        applicable_schemes.append(nfsm)
        area_hectares = area_acres * 0.4047
        estimated_nfsm = min(nfsm.max_benefit_amount * area_hectares, 50000)
        total_benefits += estimated_nfsm
        recommendations.append(
            f"Apply for {nfsm.scheme_name} - Potential benefit: "
            f"₹{estimated_nfsm:,.0f} for {area_acres:.1f} acres"
        )

    pm_kisan = _check_pm_kisan_eligibility()
    applicable_schemes.append(pm_kisan)
    total_benefits += pm_kisan.max_benefit_amount
    recommendations.append(
        "Ensure PM-KISAN registration for ₹6,000/year income support"
    )

    rkvy = _check_rkvy_eligibility(crop)
    if rkvy:
        applicable_schemes.append(rkvy)
        recommendations.append(
            f"Explore {rkvy.scheme_name} for value addition and "
            f"infrastructure development projects"
        )

    pmfby = _check_pmfby_eligibility(crop)
    applicable_schemes.append(pmfby)
    recommendations.append(
        f"Enroll in {pmfby.scheme_name} for crop insurance protection"
    )

    smam = _check_smam_eligibility()
    applicable_schemes.append(smam)
    if area_acres > 5:
        recommendations.append(
            f"Consider SMAM subsidy for farm mechanization "
            f"(up to ₹{smam.max_benefit_amount:,.0f} per machine)"
        )

    shc = _check_soil_health_card_eligibility()
    applicable_schemes.append(shc)
    recommendations.append(
        "Get Soil Health Card for optimized fertilizer recommendations"
    )

    return GovernmentSchemesResult(
        crop=crop,
        area_acres=area_acres,
        applicable_schemes=applicable_schemes,
        total_potential_benefits=total_benefits,
        priority_recommendations=recommendations,
    )


def calculate_total_benefits(
    schemes_result: GovernmentSchemesResult,
    include_insurance: bool = False,
) -> Dict[str, Union[float, Dict[str, float]]]:
    breakdown = {}
    total = 0.0

    for scheme in schemes_result["applicable_schemes"]:
        if scheme.eligible:
            if scheme.scheme_code == "PM-KISAN":
                amount = scheme.max_benefit_amount
            elif scheme.scheme_code == "NFSM":
                area_hectares = schemes_result["area_acres"] * 0.4047
                amount = min(scheme.max_benefit_amount * area_hectares, 50000)
            elif scheme.scheme_code == "SMAM":
                amount = 0
            elif scheme.scheme_code == "PMFBY" and not include_insurance:
                amount = 0
            else:
                amount = 0

            breakdown[scheme.scheme_code] = amount
            total += amount

    return {
        "total_guaranteed_benefits": total,
        "potential_additional_benefits": schemes_result["total_potential_benefits"]
        - total,
        "scheme_wise_breakdown": breakdown,
        "per_acre_benefit": total / schemes_result["area_acres"]
        if schemes_result["area_acres"] > 0
        else 0,
    }


def get_scheme_application_guide(scheme_code: str) -> Dict[str, any]:
    guides = {
        "PM-KISAN": {
            "steps": [
                "Visit nearest Common Service Centre (CSC) or agriculture office",
                "Submit application with Aadhaar and land documents",
                "Ensure bank account is linked with Aadhaar",
                "Verify status on pmkisan.gov.in portal",
            ],
            "timeline": "30-45 days for first installment",
            " helpline": "155261 / 011-24300606",
        },
        "NFSM": {
            "steps": [
                "Contact District Agriculture Officer",
                "Submit crop demonstration proposal",
                "Attend training programs",
                "Implement recommended practices",
            ],
            "timeline": "Seasonal (Kharif/Rabi)",
            "helpline": "State Agriculture Department",
        },
        "PMFBY": {
            "steps": [
                "Contact bank (for loanee farmers) or CSC (for non-loanee)",
                "Submit proposal form before sowing",
                "Pay applicable premium",
                "Receive policy document",
            ],
            "timeline": "Before sowing season",
            "helpline": "1800-180-1551",
        },
        "SMAM": {
            "steps": [
                "Identify required machinery from approved list",
                "Get quotation from authorized dealer",
                "Submit application to agriculture department",
                "Receive subsidy after purchase verification",
            ],
            "timeline": "45-60 days after application",
            "helpline": "State Agriculture Department",
        },
    }

    return guides.get(scheme_code, {"error": "Scheme guide not available"})
