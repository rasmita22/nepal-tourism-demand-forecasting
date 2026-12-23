import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")


def save_arrivals_trend(df, output_path):
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=df, x="date", y="total_arrivals", ax=ax, color="#c62828")
    ax.set(title="Monthly International Tourist Arrivals in Nepal", xlabel="Year", ylabel="Arrivals")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_monthly_seasonality(df, output_path):
    plot_df = df.assign(month=df["date"].dt.month_name().str[:3])
    order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=plot_df, x="month", y="total_arrivals", order=order, ax=ax, color="#42a5f5")
    ax.set(title="Seasonality of Tourist Arrivals", xlabel="Month", ylabel="Arrivals")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_forecast_plot(history, forecast, output_path):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(history["date"].tail(36), history["total_arrivals"].tail(36), label="Historical")
    ax.plot(forecast["date"], forecast["forecast_arrivals"], "--o", label="Forecast")
    ax.set(title="Nepal Tourism Demand: 12-Month Forecast", xlabel="Date", ylabel="Arrivals")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

