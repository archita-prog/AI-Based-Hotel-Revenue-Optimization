
import pandas as pd


def calculate_pricing_scenario(
    forecasted_demand,
    current_adr,
    price_change_pct,
    demand_change_pct
):
    if forecasted_demand < 0:
        raise ValueError("Forecasted demand cannot be negative.")

    if current_adr <= 0:
        raise ValueError("ADR must be greater than zero.")

    if price_change_pct <= -100:
        raise ValueError("Price change must be greater than -100%.")

    if demand_change_pct < -100:
        raise ValueError("Demand change cannot be below -100%.")

    proposed_adr = current_adr * (1 + price_change_pct / 100)

    adjusted_demand = (
        forecasted_demand * (1 + demand_change_pct / 100)
    )

    current_revenue = current_adr * forecasted_demand
    proposed_revenue = proposed_adr * adjusted_demand

    revenue_difference = proposed_revenue - current_revenue

    revenue_change_pct = (
        (revenue_difference / current_revenue) * 100
        if current_revenue > 0 else 0
    )

    return {
        "Price Change (%)": price_change_pct,
        "Demand Change (%)": demand_change_pct,
        "Proposed ADR": round(proposed_adr, 2),
        "Adjusted Demand": round(adjusted_demand, 2),
        "Estimated Revenue": round(proposed_revenue, 2),
        "Revenue Difference": round(revenue_difference, 2),
        "Revenue Change (%)": round(revenue_change_pct, 2)
    }


def compare_pricing_scenarios(
    forecasted_demand,
    current_adr,
    scenarios
):
    results = []

    current_revenue = forecasted_demand * current_adr

    for price_change, demand_change in scenarios:

        result = calculate_pricing_scenario(
            forecasted_demand,
            current_adr,
            price_change,
            demand_change
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Estimated Revenue",
        ascending=False
    ).reset_index(drop=True)

    results_df["Current Revenue"] = current_revenue

    return results_df


if __name__ == "__main__":

    forecasted_demand = 100
    current_adr = 100

    scenarios = [
        (0, 0),
        (5, -2),
        (10, -5),
        (15, -10),
        (-5, 3),
        (-10, 6)
    ]

    comparison = compare_pricing_scenarios(
        forecasted_demand,
        current_adr,
        scenarios
    )

    print("\nPRICING SCENARIO COMPARISON")
    print(comparison.to_string(index=False))

    best_scenario = comparison.iloc[0]

    print("\nBEST REVENUE SCENARIO")
    print(best_scenario)
