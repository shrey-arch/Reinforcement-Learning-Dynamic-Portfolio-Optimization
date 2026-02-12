uvicorn backend_api:app --reload --port 8000
python app.py


SPY: Think of this as a fund that owns a small slice of the 500 biggest companies in the US stock market. So, if the overall US stock market does well, SPY will likely do well too.
QQQ: This is a fund that focuses mainly on 100 of the biggest technology and innovation-focused companies, like Apple and Microsoft. It's heavily focused on the tech industry, so its performance is a good indicator of how that sector is doing.
TLT: This fund invests in US government bonds that won't be repaid for over 20 years. It's considered a safer investment than stocks and usually does well when investors are nervous about the economy.
GLD: This fund holds gold. Instead of buying physical gold bars, you can buy shares of GLD, which are backed by gold. It's seen as a safe investment during times of economic uncertainty and tends to do well when stocks are going down.

### **Annualized Return**

Annualized Return is the geometric average rate of growth an investment generates each year over a specific period. It is calculated in a way that accounts for the compounding effects of gains and losses, providing a smoothed-out annual growth rate. This metric allows for the direct comparison of investment performance across different time horizons, such as comparing a three-year return to a five-year return. Theoretically, it represents the constant annual rate of return that would have grown the initial investment to its final value.

### **Volatility**

Volatility is a statistical measure of the dispersion of an asset's returns, typically quantified as the standard deviation of those returns. It represents the degree of variation or uncertainty in the asset's price movements over time. Theoretically, in models like Modern Portfolio Theory, volatility is used as a proxy for total investment risk. A higher volatility indicates a wider range of potential outcomes and greater price unpredictability.

### **Sharpe Ratio**

The Sharpe Ratio is a measure for calculating risk-adjusted return, developed by William F. Sharpe. It is defined as the average return earned in excess of the risk-free rate per unit of volatility or total risk. The formula is the portfolio's excess return divided by its standard deviation. A higher ratio indicates that an investor is being more compensated for each unit of risk undertaken.

### **Max Drawdown**

Max Drawdown (MDD) measures the largest single peak-to-trough decline in an investment's value over a specified historical period. It is expressed as a percentage loss from the highest historical value to the subsequent lowest point before a new high is established. Theoretically, it is a key metric for understanding the worst-case scenario risk and potential capital erosion. It focuses exclusively on downside volatility and is critical for assessing loss tolerance and recovery potential.


Final Project Statement
The goal of this project is to develop a Reinforcement Learning (RL)-based dynamic portfolio optimization framework that intelligently allocates capital across multiple financial assets to maximize risk-adjusted returns. By leveraging historical ETF market data and engineered features such as returns, volatility, and technical indicators, the RL agent learns adaptive allocation strategies that respond to changing market conditions. This approach aims to outperform traditional static allocation strategies like equal-weight portfolios, buy-and-hold, and Markowitz efficient frontier allocations.
To demonstrate and communicate the effectiveness of this approach, I am building an interactive web dashboard that simulates the RL agent’s decision-making process over historical periods. The dashboard visualizes dynamic asset allocations, portfolio growth, risk metrics, and regime-specific behavior, making the complex RL-driven strategy transparent and accessible for educational and research purposes.
Tech Stack
To deliver a robust yet cost-effective Minimum Viable Product (MVP), I am using a free and modern open-source technology stack:
Data Acquisition & Processing:
Historical financial data is sourced via free APIs (e.g., Yahoo Finance with yfinance), processed locally using Pandas and saved in efficient formats like CSV or Parquet.
RL Model Development & Training:
The reinforcement learning environment and agents are implemented in Python, leveraging the stable-baselines3 library for algorithms like PPO and DDPG, running entirely on local CPU/GPU resources without cloud costs.
Backend & Model Serving:
Model inference and logic are integrated directly into the application, minimizing complexity. For separation of concerns, lightweight APIs may be implemented using FastAPI or Flask if needed, all running locally.
Frontend & Visualization:
The user-facing interactive dashboard is built with Streamlit, complemented by Plotly for dynamic and informative visualizations of portfolio allocations, returns, and risk analytics.
Development & Deployment:
The entire development environment utilizes free tools such as VSCode, JupyterLab, and Git/GitHub for version control and collaboration. For deployment and sharing, I plan to use free-tier cloud platforms like Streamlit Cloud or Heroku if public access is required.
This project exemplifies how modern machine learning techniques, specifically reinforcement learning, can be harnessed within practical constraints to create adaptive portfolio management tools. By focusing on open-source tools and free resources, the project is both accessible and replicable, serving as a strong foundation for further research or eventual real-world applications.
🕒 Realistic Time Estimate for MVP Completion
Phase 1: Data Gathering & Preprocessing (1–2 weeks)
Download historical ETF data (e.g., SPY, TLT, QQQ, GLD) via yfinance or Alpha Vantage.
Engineer features: returns, volatility, momentum, moving averages, regime labels (optional).
Clean data and create train/test splits.
Write utility functions to load and preprocess data.
Phase 2: Environment & RL Agent Setup (2–3 weeks)
Design Gym-like trading environment with state, action, reward functions.
Implement portfolio management logic (weights sum to 1, transaction cost model).
Set up stable-baselines3 RL algorithms (start with PPO or DDPG).
Train initial RL agent on historical data — debug, tune hyperparameters.
Save trained models.
Phase 3: Benchmark Strategies & Evaluation Metrics (1 week)
Implement baseline strategies (equal weight, buy-and-hold, Markowitz).
Write evaluation scripts for annualized return, Sharpe ratio, max drawdown, turnover.
Backtest benchmarks and compare against RL agent.
Phase 4: Streamlit Dashboard Development (1–2 weeks)
Build dashboard pages for: overview, allocations, performance & risk, regime analysis, technical details.
Integrate RL model inference into dashboard backend.
Add interactive charts with Plotly or Streamlit components.
Test usability and data flow end-to-end.
Phase 5: Final Polishing & Documentation (1 week)
Refine visualizations, add tooltips and explanations.
Write project documentation and methodology description.
Prepare a README and presentation/demo materials.
Total Estimated Time: ~6 to 9 weeks
🧑‍🏫 Notes on Timeline Variability
If you’re experienced with RL and Python, you might push closer to 6 weeks.
If you’re learning some parts on the fly or juggling other commitments, budget for 8-9 weeks.
Adding complex regime classification or advanced transaction cost models will add extra time.
Working collaboratively or with mentors can speed up debugging and model tuning.
📈 Tips to Stay on Track
Use agile development: build quick prototypes and iterate.
Focus on core MVP features first — percentage allocations, PPO agent, basic Streamlit charts.
Avoid scope creep; save advanced features (macro inputs, offline RL, etc.) for post-MVP.
Use version control with Git to manage progress.
Allocate regular blocks of focused time (e.g., 1-2 hours daily or weekend sprints).
