"""Actionable insights generator for agricultural decision-making.

Transforms risk assessments, financial projections, and scheme eligibility
into actionable recommendations for farmers.
"""

from typing import Dict, List, Optional, TypedDict, Union
from dataclasses import dataclass
from enum import Enum


class InsightPriority(Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class InsightCategory(Enum):
    RISK = "risk"
    FINANCIAL = "financial"
    OPERATIONAL = "operational"
    STRATEGIC = "strategic"
    SCHEME = "scheme"


@dataclass
class ActionableInsight:
    priority: InsightPriority
    category: InsightCategory
    title: str
    description: str
    action_items: List[str]
    expected_impact: str
    timeline: str


class CropComparisonInsight(TypedDict):
    recommended_crop: str
    comparison_summary: str
    key_advantages: List[str]
    trade_offs: List[str]
    switch_recommendation: str


def generate_risk_insights(
    risk_components: Dict[str, Dict],
    overall_risk_level: str,
    crop: str,
) -> List[ActionableInsight]:
    insights = []

    high_risk_components = [
        name for name, comp in risk_components.items() if comp.get("score", 0) > 0.5
    ]

    if overall_risk_level == "High":
        insights.append(
            ActionableInsight(
                priority=InsightPriority.HIGH,
                category=InsightCategory.RISK,
                title=f"High Risk Alert for {crop}",
                description=(
                    f"Overall risk level is HIGH due to significant challenges in "
                    f"{', '.join(high_risk_components)}. Immediate intervention required."
                ),
                action_items=[
                    "Consider alternative crop varieties with better stress tolerance",
                    "Implement protective irrigation systems",
                    "Apply for PMFBY crop insurance immediately",
                    "Consult with local agriculture extension officer",
                ],
                expected_impact="Risk reduction by 30-40% with proper mitigation",
                timeline="Immediate (within 2 weeks)",
            )
        )
    elif overall_risk_level == "Medium":
        insights.append(
            ActionableInsight(
                priority=InsightPriority.MEDIUM,
                category=InsightCategory.RISK,
                title=f"Moderate Risk for {crop}",
                description=(
                    f"Risk level is MODERATE. Monitor "
                    f"{', '.join(high_risk_components)} closely."
                ),
                action_items=[
                    "Implement preventive measures for identified risk factors",
                    "Set up regular monitoring schedule",
                    "Maintain contingency plans for adverse conditions",
                ],
                expected_impact="Maintain current risk level, prevent escalation",
                timeline="Short-term (within 1 month)",
            )
        )

    rainfall = risk_components.get("rainfall", {})
    if rainfall.get("score", 0) > 0.5:
        insights.append(
            ActionableInsight(
                priority=InsightPriority.HIGH,
                category=InsightCategory.OPERATIONAL,
                title="Rainfall Variability Risk",
                description=rainfall.get(
                    "description", "Significant rainfall deviation detected"
                ),
                action_items=[
                    "Install water conservation structures (farm ponds, check dams)",
                    "Adopt drought-resistant or waterlogging-tolerant varieties",
                    "Implement precision irrigation (drip/sprinkler)",
                    "Consider crop insurance for weather-related losses",
                ],
                expected_impact="20-30% reduction in rainfall-related yield loss",
                timeline="Before sowing season",
            )
        )

    temp = risk_components.get("temperature", {})
    if temp.get("score", 0) > 0.4:
        insights.append(
            ActionableInsight(
                priority=InsightPriority.MEDIUM,
                category=InsightCategory.OPERATIONAL,
                title="Temperature Stress Management",
                description=temp.get(
                    "description", "Temperature outside optimal range"
                ),
                action_items=[
                    "Adjust sowing dates to avoid peak temperature stress",
                    "Use stress-tolerant crop varieties",
                    "Implement mulching for soil temperature regulation",
                    "Consider intercropping for microclimate modification",
                ],
                expected_impact="15-25% better yield under temperature stress",
                timeline="Pre-sowing planning",
            )
        )

    pest = risk_components.get("pest", {})
    if pest.get("score", 0) > 0.5:
        insights.append(
            ActionableInsight(
                priority=InsightPriority.HIGH,
                category=InsightCategory.OPERATIONAL,
                title="High Pest & Disease Risk",
                description=pest.get(
                    "description", "Favorable conditions for pest proliferation"
                ),
                action_items=[
                    "Implement Integrated Pest Management (IPM) practices",
                    "Install pheromone traps for pest monitoring",
                    "Schedule weekly crop scouting",
                    "Keep bio-pesticides ready for preventive application",
                ],
                expected_impact="Reduce pest damage by 40-60%",
                timeline="Immediate monitoring, preventive application",
            )
        )

    return insights


def generate_financial_insights(
    expected_return_per_acre: float,
    risk_score: float,
    crop: str,
    area_acres: float,
) -> List[ActionableInsight]:
    insights = []

    if expected_return_per_acre < 15000:
        insights.append(
            ActionableInsight(
                priority=InsightPriority.MEDIUM,
                category=InsightCategory.FINANCIAL,
                title="Low Return Potential",
                description=(
                    f"Expected return of ₹{expected_return_per_acre:,.0f}/acre is below optimal. "
                    f"Consider strategies to improve profitability."
                ),
                action_items=[
                    "Explore high-value crop varieties or hybrids",
                    "Investigate value addition opportunities (processing, packaging)",
                    "Check eligibility for NFSM subsidies to reduce input costs",
                    "Consider contract farming for assured prices",
                ],
                expected_impact="Potential 25-40% increase in net returns",
                timeline="Next cropping season",
            )
        )
    elif expected_return_per_acre > 35000:
        insights.append(
            ActionableInsight(
                priority=InsightPriority.LOW,
                category=InsightCategory.FINANCIAL,
                title="High Return Opportunity",
                description=(
                    f"Expected return of ₹{expected_return_per_acre:,.0f}/acre is excellent. "
                    f"Maximize this opportunity with proper risk management."
                ),
                action_items=[
                    "Secure crop insurance to protect high-value investment",
                    "Document best practices for future replication",
                    "Consider expanding area under this crop",
                    "Explore premium market channels",
                ],
                expected_impact="Maintain high returns, minimize downside risk",
                timeline="Current season",
            )
        )

    if risk_score > 60 and expected_return_per_acre > 25000:
        insights.append(
            ActionableInsight(
                priority=InsightPriority.HIGH,
                category=InsightCategory.STRATEGIC,
                title="High Risk-High Return Scenario",
                description=(
                    f"{crop} offers high returns (₹{expected_return_per_acre:,.0f}/acre) "
                    f"but carries elevated risk (score: {risk_score:.0f}/100). "
                    f"Risk mitigation is critical."
                ),
                action_items=[
                    "Mandatory enrollment in PMFBY crop insurance",
                    "Diversify across 2-3 crops to spread risk",
                    "Maintain emergency fund for 20% of expected investment",
                    "Invest only surplus capital in high-risk crops",
                ],
                expected_impact="Capture upside while limiting potential losses to 10-15%",
                timeline="Before sowing",
            )
        )

    total_investment = expected_return_per_acre * area_acres
    if total_investment > 500000:
        insights.append(
            ActionableInsight(
                priority=InsightPriority.MEDIUM,
                category=InsightCategory.FINANCIAL,
                title="Large Investment Exposure",
                description=(
                    f"Total investment of ₹{total_investment:,.0f} for {area_acres:.1f} acres. "
                    f"Ensure adequate risk coverage."
                ),
                action_items=[
                    "Verify comprehensive crop insurance coverage",
                    "Explore credit facilities with interest subvention",
                    "Consider partial hedging through forward contracts",
                    "Maintain detailed financial records for subsidy claims",
                ],
                expected_impact="Financial security for large-scale operation",
                timeline="Pre-season preparation",
            )
        )

    return insights


def generate_scheme_insights(
    schemes,
    total_benefits: float,
    crop: str,
) -> List[ActionableInsight]:
    insights = []

    def _get_scheme_attr(scheme, attr, default=None):
        if hasattr(scheme, attr):
            return getattr(scheme, attr)
        return scheme.get(attr, default) if isinstance(scheme, dict) else default

    pm_kisan = next(
        (s for s in schemes if _get_scheme_attr(s, "scheme_code") == "PM-KISAN"), None
    )
    if pm_kisan and _get_scheme_attr(pm_kisan, "eligible"):
        insights.append(
            ActionableInsight(
                priority=InsightPriority.HIGH,
                category=InsightCategory.SCHEME,
                title="PM-KISAN Income Support Available",
                description=(
                    "₹6,000/year direct income support available. "
                    "Ensure registration and Aadhaar-bank linking."
                ),
                action_items=[
                    "Verify registration status on pmkisan.gov.in",
                    "Ensure Aadhaar is linked to bank account",
                    "Update land records if recently purchased",
                    "Contact CSC if not receiving installments",
                ],
                expected_impact="₹6,000/year guaranteed income support",
                timeline="Ongoing (installments every 4 months)",
            )
        )

    nfsm = next(
        (s for s in schemes if _get_scheme_attr(s, "scheme_code") == "NFSM"), None
    )
    if nfsm and _get_scheme_attr(nfsm, "eligible"):
        benefit_amount = _get_scheme_attr(nfsm, "max_benefit_amount", 0)
        category = _get_scheme_attr(nfsm, "category", "NFSM")
        insights.append(
            ActionableInsight(
                priority=InsightPriority.MEDIUM,
                category=InsightCategory.SCHEME,
                title=f"NFSM Subsidy for {crop}",
                description=(
                    f"{category} benefits available: "
                    f"₹{benefit_amount:,.0f}/hectare for inputs and demonstrations."
                ),
                action_items=[
                    "Contact District Agriculture Officer for enrollment",
                    "Attend mandatory training on recommended practices",
                    "Maintain demonstration plot as per guidelines",
                    "Submit utilization certificates on time",
                ],
                expected_impact=f"Input cost reduction up to ₹{benefit_amount:,.0f}/hectare",
                timeline="Before sowing season",
            )
        )

    pmfby = next(
        (s for s in schemes if _get_scheme_attr(s, "scheme_code") == "PMFBY"), None
    )
    if pmfby and _get_scheme_attr(pmfby, "eligible"):
        insights.append(
            ActionableInsight(
                priority=InsightPriority.HIGH,
                category=InsightCategory.SCHEME,
                title="Crop Insurance Mandatory",
                description=(
                    f"PMFBY insurance available for {crop}. "
                    f"Highly recommended given risk profile."
                ),
                action_items=[
                    "Enroll before sowing deadline",
                    "For loanee farmers: automatic through bank",
                    "For non-loanee: visit CSC or insurance company",
                    "Keep premium payment receipt safely",
                ],
                expected_impact="Protection against yield loss and revenue protection",
                timeline="Before sowing (strict deadline)",
            )
        )

    if total_benefits > 20000:
        insights.append(
            ActionableInsight(
                priority=InsightPriority.MEDIUM,
                category=InsightCategory.SCHEME,
                title="Significant Government Support Available",
                description=(
                    f"Total potential benefits of ₹{total_benefits:,.0f} identified. "
                    f"Ensure all applications are submitted timely."
                ),
                action_items=[
                    "Create calendar of application deadlines",
                    "Prepare all documents in advance",
                    "Submit applications at least 2 weeks before deadline",
                    "Follow up regularly on application status",
                ],
                expected_impact=f"Secure ₹{total_benefits:,.0f} in government support",
                timeline="As per scheme schedules",
            )
        )

    return insights


def compare_crops(
    crop1: str,
    crop1_risk: float,
    crop1_return: float,
    crop2: str,
    crop2_risk: float,
    crop2_return: float,
) -> CropComparisonInsight:
    risk_diff = crop1_risk - crop2_risk
    return_diff = crop1_return - crop2_return

    if return_diff > 0 and risk_diff < 0:
        recommendation = (
            f"{crop1} is clearly superior with higher returns and lower risk"
        )
        advantages = [
            f"Higher returns by ₹{return_diff:,.0f}/acre",
            "Lower risk profile",
        ]
    elif return_diff < 0 and risk_diff > 0:
        recommendation = (
            f"{crop2} is clearly superior with higher returns and lower risk"
        )
        advantages = [
            f"Higher returns by ₹{abs(return_diff):,.0f}/acre",
            "Lower risk profile",
        ]
    elif return_diff > 5000 and risk_diff < 15:
        recommendation = (
            f"{crop1} offers better returns with manageable additional risk"
        )
        advantages = [f"Significantly higher returns (₹{return_diff:,.0f}/acre)"]
    elif risk_diff > 15 and return_diff > -3000:
        recommendation = f"{crop2} is safer choice despite slightly lower returns"
        advantages = ["Much lower risk (beginner-friendly)"]
    else:
        recommendation = "Both crops are comparable; decision depends on risk appetite"
        advantages = ["Similar risk-return profile"]

    trade_offs = []
    if risk_diff > 10:
        trade_offs.append(f"{crop1} carries {risk_diff:.0f} points higher risk")
    elif risk_diff < -10:
        trade_offs.append(f"{crop2} carries {abs(risk_diff):.0f} points higher risk")

    if return_diff > 5000:
        trade_offs.append(f"{crop2} gives ₹{abs(return_diff):,.0f}/acre lower returns")
    elif return_diff < -5000:
        trade_offs.append(f"{crop1} gives ₹{return_diff:,.0f}/acre lower returns")

    summary = (
        f"{crop1}: Risk {crop1_risk:.0f}/100, Return ₹{crop1_return:,.0f}/acre vs "
        f"{crop2}: Risk {crop2_risk:.0f}/100, Return ₹{crop2_return:,.0f}/acre"
    )

    return CropComparisonInsight(
        recommended_crop=crop1
        if (return_diff > 0 and risk_diff <= 10) or (return_diff > 10000)
        else crop2,
        comparison_summary=summary,
        key_advantages=advantages,
        trade_offs=trade_offs,
        switch_recommendation=recommendation,
    )


def generate_comprehensive_insights(
    crop: str,
    risk_data: Dict,
    financial_data: Dict,
    schemes_data: Dict,
    alternative_crops: Optional[List[str]] = None,
) -> Dict[str, Union[List[ActionableInsight], CropComparisonInsight, str]]:
    all_insights = []

    risk_insights = generate_risk_insights(
        risk_data.get("components", {}),
        risk_data.get("overall_risk_level", "Medium"),
        crop,
    )
    all_insights.extend(risk_insights)

    financial_insights = generate_financial_insights(
        financial_data.get("return_per_acre", 20000),
        risk_data.get("total_risk_score", 50),
        crop,
        financial_data.get("area_acres", 1.0),
    )
    all_insights.extend(financial_insights)

    scheme_insights = generate_scheme_insights(
        schemes_data.get("applicable_schemes", []),
        schemes_data.get("total_potential_benefits", 0),
        crop,
    )
    all_insights.extend(scheme_insights)

    all_insights.sort(
        key=lambda x: (
            0
            if x.priority == InsightPriority.HIGH
            else 1
            if x.priority == InsightPriority.MEDIUM
            else 2
        )
    )

    return {
        "insights": all_insights,
        "high_priority_count": sum(
            1 for i in all_insights if i.priority == InsightPriority.HIGH
        ),
        "total_insights": len(all_insights),
        "primary_recommendation": all_insights[0].title
        if all_insights
        else "No specific recommendations",
    }


def format_insight_for_display(insight: ActionableInsight) -> str:
    priority_emoji = {
        InsightPriority.HIGH: "🔴",
        InsightPriority.MEDIUM: "🟡",
        InsightPriority.LOW: "🟢",
    }.get(insight.priority, "⚪")

    category_icon = {
        InsightCategory.RISK: "⚠️",
        InsightCategory.FINANCIAL: "💰",
        InsightCategory.OPERATIONAL: "🚜",
        InsightCategory.STRATEGIC: "📊",
        InsightCategory.SCHEME: "🏛️",
    }.get(insight.category, "📌")

    lines = [
        f"{priority_emoji} {category_icon} {insight.title}",
        f"   {insight.description}",
        "",
        "   Actions:",
    ]
    for action in insight.action_items:
        lines.append(f"   • {action}")
    lines.extend(
        [
            "",
            f"   Expected Impact: {insight.expected_impact}",
            f"   Timeline: {insight.timeline}",
        ]
    )

    return "\n".join(lines)
