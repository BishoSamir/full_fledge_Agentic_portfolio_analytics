import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

try:
    from .output_structure import CustomJSONEncoder
except ImportError:
    from output_structure import CustomJSONEncoder


WALLET_IDS = ("MASR41", "MASR54", "MASR73", "MISR50")
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "output_json"
BENCHMARK_PATH = SCRIPT_DIR / "EGX_Index" / "EGX 30 Historical Data_sample.csv"
BENCHMARK_WEIGHTS_PATH = SCRIPT_DIR / "EGX_Index" / "EGX30.csv"

# Presentation metadata for the compact array values emitted by the existing
# allocation functions below. This documents the JSON contract without
# changing any analytics calculation or stored analytics value.
ALLOCATION_CONCENTRATION_PRESENTATION = {
    "summary": [
        {
            "key": "exposure",
            "label": "Invested portfolio weight",
            "description": "Sum of current holding weights as a share of net assets.",
            "format": "decimal_percent",
        },
        {
            "key": "cash",
            "label": "Cash allocation",
            "description": "Share of net assets held as cash.",
            "format": "decimal_percent",
        },
        {
            "key": "active_shares",
            "label": "Active share",
            "description": "Portfolio weight that differs from the EGX benchmark.",
            "format": "percent",
        },
    ],
    "tables": {
        "worst_5_by_percentage_change": {
            "title": "Weakest holdings by return",
            "description": "Lowest market-price return versus average cost.",
            "columns": ["Holding (ISIN)", "Price return vs average cost"],
            "format": "decimal_percent",
        },
        "top_5_by_percentage_change": {
            "title": "Strongest holdings by return",
            "description": "Highest market-price return versus average cost.",
            "columns": ["Holding (ISIN)", "Price return vs average cost"],
            "format": "decimal_percent",
        },
        "worst_5_by_value_change": {
            "title": "Largest value losses",
            "description": "Lowest current market value compared with total cost.",
            "columns": ["Holding (ISIN)", "Market value change vs cost"],
            "format": "number",
        },
        "top_5_by_value_change": {
            "title": "Largest value gains",
            "description": "Highest current market value compared with total cost.",
            "columns": ["Holding (ISIN)", "Market value change vs cost"],
            "format": "number",
        },
        "sector_asset_allocation": {
            "title": "Sector allocation and contribution",
            "description": "Each row is [portfolio allocation, sum of constituent returns versus average cost, contribution to portfolio return].",
            "columns": [
                {"label": "Sector", "source": "name", "format": "text"},
                {"label": "Portfolio allocation", "index": 0, "format": "decimal_percent"},
                {"label": "Sum of holding returns vs average cost", "index": 1, "format": "decimal_percent", "signal": True},
                {"label": "Contribution to portfolio return", "index": 2, "format": "decimal_percent", "signal": True},
            ],
        },
        "top_20_holding": {
            "title": "Top holdings and concentration",
            "description": "Each row is [portfolio allocation, return versus average cost, contribution to portfolio return].",
            "columns": [
                {"label": "Holding (ISIN)", "source": "name", "format": "text"},
                {"label": "Portfolio allocation", "index": 0, "format": "decimal_percent"},
                {"label": "Return vs average cost", "index": 1, "format": "decimal_percent", "signal": True},
                {"label": "Contribution to portfolio return", "index": 2, "format": "decimal_percent", "signal": True},
            ],
        },
        "top_10_by_weight_diff": {
            "title": "Largest active weights versus EGX",
            "description": "Portfolio and benchmark weights for holdings with the greatest absolute weight difference.",
            "columns": ["Holding", "Portfolio allocation", "EGX benchmark allocation", "Active weight"],
        },
    },
}

# The existing metric functions use these values as per-run caches/context.
egx = None
memo = {}
'''
Modification 1: remove all (cash_specific_date() + sum market value) and use the explicit total amount of portfolio -> 
'''


def total_return(df , dic) ->dict:
    df['P/L'] = (df['market_price'] - df['average_cost']) / df['average_cost']
    df['CTRB'] = df['P/L'] * df['percentage_to_net_asset']
    initial_date = df['date'].min()
    last_date = df['date'].max()
    dic['initial_date'] = initial_date
    dic['last_date'] = last_date
    initialized_portfolio = df[df['date'] == initial_date]
    last_updated_portfolio = df[df['date'] == last_date]
    dic['initial_portfolio_value'] = (initialized_portfolio['net_assets']).values[0]
    dic['current_portfolio_value'] = (last_updated_portfolio['net_assets']).values[0]
    dic['total_return'] = (dic['current_portfolio_value'] - dic['initial_portfolio_value']) / dic['initial_portfolio_value'] * 100
    return dic

def backward_3_months_return(df , egx , dic)->dict:
    subset_df = df[df['date'] >= (dic['last_date'] - relativedelta(months=3))].copy()
    subset_egx = egx[egx['Date'] >= (dic['last_date'] - relativedelta(months=3))].copy()
    min_date = subset_df['date'].min()
    max_date = subset_df['date'].max()
    start_assets_portfolio = total_assets_specific_date(df , min_date)
    end_assets_portfolio = total_assets_specific_date(df , max_date)
    start_assets_egx = egx[egx['Date'] == min_date]['Price'].values[0]
    end_assets_egx = egx[egx['Date'] == max_date]['Price'].values[0]
    dic['backward_3_months_return_portfolio'] = (end_assets_portfolio - start_assets_portfolio) / start_assets_portfolio * 100
    dic['backward_3_months_return_egx'] = (end_assets_egx - start_assets_egx) / start_assets_egx * 100
    return dic

def get_right_egx_dates(dic):
    global egx
    egx = egx[egx['Date'].isin(dic['dates'])]
    return None

def time_weighted_return(df, dic) -> dict:
    dates = df['date'].sort_values().unique()
    gains , losses = [] , []
    sum_gains , sum_losses = 0 , 0
    dic['dates'] = dates
    dic['portfolio_growth_return_daily'] = []
    dic['portfolio_daily_net_profit'] = []
    dic['portfolio_time_weighted_return'] = 1.0
    for ind in range(len(dates) - 1):
        date_t0 = dates[ind]
        date_t1 = dates[ind + 1]
        bv = total_assets_specific_date(df, date_t0)
        ev = total_assets_specific_date(df, date_t1)
        if ev > bv:
            gains.append(ev - bv)
            sum_gains += (ev - bv)
        else:
            losses.append(ev - bv)
            sum_losses += abs(ev - bv)
        growth = (ev - bv) / bv
        dic['portfolio_growth_return_daily'].append((date_t1, growth))
        dic['portfolio_daily_net_profit'].append((date_t1, ev - bv))
        dic['portfolio_time_weighted_return'] *= (1 + growth)
    dic['portfolio_time_weighted_return'] = (dic['portfolio_time_weighted_return'] - 1) * 100
    dic['portfolio_gain_loss_money_ratio'] = sum_gains / sum_losses if sum_losses != 0 else 'inf'
    dic['portfolio_quality_of_strategy'] = (sum_gains - sum_losses) / (sum_gains + sum_losses)
    return dic

def growth_last_n_days(df , dic) ->dict:
    # you should run this function after ' time_weighted_return '
    for i in [5 , 10 , 15 , 20 , 25 , 30]:
        tmp = dic['portfolio_growth_return_daily'][-i : ]
        dic[f'growth_last_{i}_days'] = 1
        for date , growth in tmp:
            dic[f'growth_last_{i}_days'] *= (1 + growth)
        dic[f'growth_last_{i}_days'] = (dic[f'growth_last_{i}_days'] - 1) * 100
    return dic

def total_assets_specific_date(df , date) -> float:
    global memo 
    if date in memo:
        return memo[date]
    memo[date] = df[df['date'] == date]['net_assets'].values[0]
    return memo[date]

def get_exposure_and_cash(df , dic) ->dict:
    dic['exposure'] = df[df['date'] == dic['last_date']]['percentage_to_net_asset'].sum()
    dic['cash'] = 1 - dic['exposure']
    return dic

def get_benchmark_daily_return(egx , dic)->None:
    egx.sort_values(by = 'Date' , inplace = True)
    egx['Price'] = egx['Price'].astype(str).str.replace(',', '').astype(float)
    egx['benchmark_egx_daily_return'] = (egx['Price'].pct_change())
    dic['benchmark_egx_daily_return'] = egx[['Date' , 'benchmark_egx_daily_return']].values.tolist()[1:]
    dic['benchmark_egx_total_return'] = (egx['Price'].iloc[-1] - egx['Price'].iloc[0]) / egx['Price'].iloc[0] * 100
    return None


def calculate_volatility(df , egx , dic)->dict:
    daily_returns = [growth for date, growth in dic['portfolio_growth_return_daily']]
    port_volatility = pd.Series(daily_returns).std()
    benchmark_volatility = (egx['benchmark_egx_daily_return'].dropna()).std() 
    dic['quarterly_portfolio_volatility'] = port_volatility * (63**0.5) * 100
    dic['quarterly_benchmark_volatility'] = benchmark_volatility * (63**0.5) * 100
    dic['annualized_portfolio_volatility'] = port_volatility * (252**0.5) * 100
    dic['annualized_benchmark_volatility'] = benchmark_volatility * (252**0.5) * 100
    return dic

def max_drawdown_last_n(df , dic)->dict:
    intervals = [5 , 10 , 15 , 21 , 63 , 126 , 252, 0] # 0 .0means from the start of the portfolio
    N = len(dic['dates'])
    dic['portfolio_daily_DrawDown'] = []
    for t in intervals :
        if (t > N) and (t != 0):
            dic[f'max_drawdown_last_{t}_days'] = np.nan
            continue
        subset = dic['dates'] if t==0 else dic['dates'][-t :] 
        peak = total_assets_specific_date(df , subset[0])
        max_dd = 0
        for date in subset:
            curr_market_value = total_assets_specific_date(df , date)
            peak = max(peak , curr_market_value)    
            dd = (peak - curr_market_value) / peak
            max_dd = max(max_dd , dd)
            if t == 0:
                dic['portfolio_daily_DrawDown'].append((date , dd))
        if t==0:
            dic[f'max_drawdown_from_beginning'] = max_dd * 100
        else:
            dic[f'max_drawdown_last_{t}_days'] = max_dd * 100
    return dic


def max_drawdown_for_index_last_n(egx , dic)->dict:
    intervals = [5 , 10 , 15 , 21 , 63 , 126 , 252, 0] # 0 .0means from the start of the portfolio
    N = len(dic['dates'])
    dic['benchmark_egx_daily_DrawDown'] = []
    for t in intervals :
        if (t > N) and (t != 0):
            dic[f'max_drawdown_last_{t}_days_egx'] = np.nan
            continue
        subset = dic['dates'] if t==0 else dic['dates'][-t :] 
        peak = egx[egx['Date'] == subset[0]]['Price'].values[0]
        max_dd = 0
        for date in subset:
            curr_value = egx[egx['Date'] == date]['Price'].values[0]
            peak = max(peak , curr_value)    
            dd = (peak - curr_value) / peak
            max_dd = max(max_dd , dd)
            if t == 0:
                dic['benchmark_egx_daily_DrawDown'].append((date , dd))
        if t==0:
            dic[f'max_drawdown_from_begining_egx'] = max_dd * 100
        else:
            dic[f'max_drawdown_last_{t}_days_egx'] = max_dd * 100
    return dic

def calc_periodic_return_portfolio(df , dic , recent_date , dates_list)->None:
    curr_value = total_assets_specific_date(df , recent_date)
    names = ['Daily' , 'Week(5d)' , 'MTD' , 'QTD' , 'YTD']
    for ind , date in enumerate(dates_list):
        prev_value = total_assets_specific_date(df , date)
        dic[f'{names[ind]}_return_portfolio'] = (curr_value - prev_value) / prev_value * 100
    # annualized_return_portfolio(df , dic , dates_list[-1] , recent_date)
    return None

def calc_periodic_return_egx(egx , dic , recent_date , dates_list)->None:
    curr_value = egx[egx['Date'] == recent_date]['Price'].values[0]
    names = ['Daily' , 'Week(5d)' , 'MTD' , 'QTD' , 'YTD']
    for ind , date in enumerate(dates_list):
        prev_value = egx[egx['Date'] == date]['Price'].values[0]
        dic[f'{names[ind]}_return_egx'] = (curr_value - prev_value) / prev_value * 100
    # annualized_return_egx(egx , dic , dates_list[-1] , recent_date)
    return None

def annualized_return_egx(egx , dic , start_time , end_time) -> None: # remove this function
    time_diff = (end_time - start_time).days
    if time_diff < 23:
        dic['annualized_return_egx'] = 'Not enough data to calculate annualized return'
        dic['annualized_return_based_on_daily_time_difference_egx'] = time_diff
        return None
    recent_value = egx[egx['Date'] == end_time]['Price'].values[0]
    start_value = egx[egx['Date'] == start_time]['Price'].values[0]
    cum_return = (recent_value - start_value) / start_value
    annual_return =  (1 + cum_return) ** (365 / time_diff) - 1
    dic[f'annualized_return_egx'] = annual_return * 100
    dic['annualized_return_based_on_daily_time_difference_egx'] = time_diff

def annualized_return_portfolio(df , dic , start_time , end_time) -> None: # remove annualized returns 
    time_diff = (end_time - start_time).days
    if time_diff < 23:
        dic['annualized_return_portfolio'] = 'Not enough data to calculate annualized return'
        dic['annualized_return_based_on_daily_time_difference_portfolio'] = time_diff
        return None
    recent_value = total_assets_specific_date(df , end_time)
    start_value = total_assets_specific_date(df , start_time)
    cum_return = (recent_value - start_value) / start_value
    annual_return =  (1 + cum_return) ** (365 / time_diff) - 1
    dic[f'annualized_return_portfolio'] = annual_return * 100
    dic['annualized_return_based_on_daily_time_difference_portfolio'] = time_diff

def get_periodic_return(df , egx , dic)->dict:
    dates = np.array(dic['dates'])
    recent_date = dic['last_date']
    start_quarter_date = recent_date.to_period('Q').start_time
    start_year_date = recent_date.to_period('Y').start_time
    start_month_date = recent_date.to_period('M').start_time
    adj_start_daily = dates[-2]
    adj_weekly_start_date = dates[-6]
    adj_start_quarter = get_valid_date(dates , start_quarter_date)
    adj_start_year = get_valid_date(dates , start_year_date)
    adj_start_month = get_valid_date(dates , start_month_date)
    calc_periodic_return_portfolio(df , dic , recent_date , [adj_start_daily , adj_weekly_start_date , adj_start_month , adj_start_quarter , adj_start_year])
    calc_periodic_return_egx(egx , dic , recent_date , [adj_start_daily , adj_weekly_start_date , adj_start_month , adj_start_quarter , adj_start_year])
    return dic 


def risk_analysis_helper(daily_returns , dic)->dict:
    pos_ret , neg_ret = [] , []
    max_neg_cons = 0 
    curr_neg_cons = 0
    for r in daily_returns:
        if r > 0:
            pos_ret.append(r)
            curr_neg_cons = 0
        else:
            neg_ret.append(abs(r))
            curr_neg_cons += 1 * (r<0)
            max_neg_cons = max(max_neg_cons , curr_neg_cons)

    sum_pos , sum_neg = np.sum(pos_ret) , np.sum(neg_ret)
    dic['avg_pos_return'] = sum_pos / len(pos_ret) * 100
    dic['gain_over_pain'] = sum_pos / sum_neg 
    dic['longest_drawdown_period'] = max_neg_cons
    return dic

def downside_deviation(daily_returns , MAR):
    daily_target_return = (1 + MAR) ** (1 / 252) - 1
    downside = np.array(daily_returns) - daily_target_return
    downside = np.where(downside < 0 , downside , 0)
    N = len(daily_returns)
    downside = ( np.sqrt(np.sum(np.square(downside)) / np.max([N - 1, 1])) )
    quarterly_downside = downside * (63**0.5)
    annualized_downside = downside * (252**0.5)
    return quarterly_downside * 100 , annualized_downside * 100

def track_error_and_IR(dic , daily_returns , egx_returns):
    tracking_error = np.std(np.array(daily_returns) - np.array(egx_returns) , ddof=1)
    quarterly_tracking_error = tracking_error * (63**0.5) * 100
    annualized_tracking_error = tracking_error * (252**0.5) * 100
    quarterly_active_return = dic['backward_3_months_return_portfolio'] - dic['backward_3_months_return_egx']
    information_ratio = (quarterly_active_return / quarterly_tracking_error)    
    return annualized_tracking_error , information_ratio

def risk_analysis(df , dic , RF = 0 , MAR = 0)->dict:
    # pass RF and mar in decimal places
    quarter_rf = (1 + RF) ** (1 / 4) - 1
    quarter_mar = (1 + MAR) ** (1 / 4) - 1
    daily_returns = [growth for date, growth in dic['portfolio_growth_return_daily']]
    egx_returns = [growth for date, growth in dic['benchmark_egx_daily_return']]
    avg_daily = np.mean(daily_returns)
    avg_neg_return = np.mean([abs(r) for r in daily_returns if r < 0])
    dic['tracking_error'] , dic['information_ratio'] = track_error_and_IR(dic , daily_returns , egx_returns)
    dic['quarterly_downside_deviation'] , dic['annualized_downside_deviation'] = downside_deviation(daily_returns , MAR)
    dic['avg_daily_return'] = avg_daily * 100
    dic['avg_neg_return'] = avg_neg_return * 100
    dic['sharpe_ratio'] = (dic['backward_3_months_return_portfolio'] - (quarter_rf * 100)) / (dic['quarterly_portfolio_volatility'])
    dic['sortino_ratio'] = (dic['backward_3_months_return_portfolio'] - (quarter_mar * 100)) / (dic['quarterly_downside_deviation'])
    dic['calmar_ratio'] =  dic['backward_3_months_return_portfolio'] / dic['max_drawdown_last_63_days']
    return risk_analysis_helper(daily_returns , dic)


def calculate_beta(egx: pd.DataFrame, dic: dict, RF: float = 0) -> dict:
    # important note : i have to check the behavior if dates from egx and portfolio is different
    port_dates   = [d for d, _ in dic['portfolio_growth_return_daily']]
    port_returns = [r for _, r in dic['portfolio_growth_return_daily']]
    port_series  = pd.Series(port_returns, index=pd.to_datetime(port_dates))
    egx = egx.copy()
    egx['Date'] = pd.to_datetime(egx['Date'])
    egx = egx.sort_values('Date').set_index('Date')
    egx_dates = [d for d, _ in dic['benchmark_egx_daily_return']]
    egx_returns = [r for _, r in dic['benchmark_egx_daily_return']]
    bench_series = pd.Series(egx_returns, index=pd.to_datetime(egx_dates))
    aligned = pd.concat([port_series, bench_series], axis=1, join='inner')
    aligned.columns = ['portfolio', 'benchmark']
    p = aligned['portfolio'].values
    b = aligned['benchmark'].values
    # correlation between portfolio and benchmark
    correlation = np.corrcoef(p, b)[0, 1]
    dic['correlation'] = correlation
    # ── 4. Beta = Cov(Rp, Rb) / Var(Rb)  [ddof=1 for sample stats] ──
    cov_matrix        = np.cov(p, b, ddof=1)   # 2×2 matrix
    covariance        = cov_matrix[0, 1]
    benchmark_variance = cov_matrix[1, 1]

    if benchmark_variance == 0:
        dic['beta']  = np.nan
        dic['quarterly_Jensen_Alpha'] = np.nan
        return dic

    beta = covariance / benchmark_variance

    #   α = E[Rp]*252 - [ RF + β * (E[Rb]*252 - RF) ]
    # avg_port_annual  = (1 + np.mean(p)) ** 252 - 1
    # avg_bench_annual = (1 + np.mean(b)) ** 252 - 1
    # alpha = avg_port_annual - (RF + beta * (avg_bench_annual - RF)) # annualized form 
    quarter_RF = ( (1 + RF) ** (1 / 4) - 1 ) * 100
    alpha = dic['backward_3_months_return_portfolio'] - (quarter_RF  + beta * (dic['backward_3_months_return_egx'] - quarter_RF )) # quarterly form
    dic['beta']  = round(beta, 4) 
    dic['quarterly_Jensen_Alpha'] = round(alpha, 4)   # annualised decimal (multiply by 100 for %)
    return dic


def get_valid_date(available_dates , hold_date):
    tmp = available_dates[available_dates < hold_date]
    if len(tmp) > 0:
        hold_date = tmp[-1]
        return hold_date
    return available_dates[0]

def benchmark_monthly_return(egx , dic)->dict:
    egx['month_year'] = egx['Date'].dt.to_period('M')
    egx['year'] = egx['Date'].dt.year
    available_years = egx['year'].unique().tolist()
    dic['benchmark_egx_available_years'] = available_years
    for y in available_years:
        dic[f'benchmark_egx_{y}_monthly_return'] = []
        hold = egx[egx['year'] == y]
        for m in hold['month_year'].unique():
            available_dates = dic['dates']
            start_date = get_valid_date(available_dates , m.start_time)
            end_date = available_dates[available_dates <= m.end_time][-1]
            ref_value = egx[egx['Date'] == end_date]['Price'].values[0]
            start_value = egx[egx['Date'] == start_date]['Price'].values[0]
            dic[f'benchmark_egx_{y}_monthly_return'].append(( m , (ref_value - start_value) / start_value * 100) )
    return dic

def portfolio_monthly_return(df , dic)->dict:
    df = df.sort_values('date')
    df['month_year'] = df['date'].dt.to_period('M')
    df['year'] = df['date'].dt.year
    available_years = df['year'].unique().tolist()
    dic['available_years'] = available_years
    for y in available_years:
        dic[f'{y}_monthly_return'] = []
        hold = df[df['year'] == y]
        for m in hold['month_year'].unique():
            available_dates = dic['dates']
            start_date = get_valid_date(available_dates , m.start_time)
            end_date = available_dates[available_dates <= m.end_time][-1]
            ref_value = total_assets_specific_date(df , end_date)
            start_value = total_assets_specific_date(df , start_date)
            dic[f'{y}_monthly_return'].append(( m , (ref_value - start_value) / start_value * 100) )
    return dic

def subtract_T_from_date(date , t):
    mapped_dic = {'W': lambda n, d: d - pd.Timedelta(weeks=n),
                  'M': lambda n, d: d - relativedelta(months=n),
                  'Y': lambda n, d: d - relativedelta(years=n)}
    num = int(t[:-1])
    unit = t[-1]
    return mapped_dic[unit](num , date)

def get_stocks_at_date(df , date):
    return df[df['date'] == date]['ISIN_code'].tolist()

def register_closed_opened_position_analytics(df , dic , winners , losers , T , position_type)->None:
    number_of_winners = len(winners)
    number_of_losers = len(losers)
    avg_winners , avg_losers = np.nan , np.nan
    
    if number_of_losers == 0 and number_of_winners == 0:
        number_of_winners , number_of_losers  = np.nan , np.nan 
    if number_of_winners > 0:
        sum_winners = sum([w[1] for w in winners])
        avg_winners = sum_winners / number_of_winners
    if number_of_losers > 0:
        sum_losers = sum([l[1] for l in losers])
        avg_losers = sum_losers / number_of_losers
    
    dic[f'{T}_number_of_winners_{position_type}'] = number_of_winners
    dic[f'{T}_number_of_losers_{position_type}'] = number_of_losers
    dic[f'{T}_number_of_win_loss_ratio_{position_type}'] = number_of_winners / number_of_losers if number_of_losers != 0 else np.nan
    dic[f'{T}_win_rate_{position_type}'] = number_of_winners / (number_of_winners + number_of_losers) * 100 if (number_of_winners + number_of_losers) != 0 else np.nan
    dic[f'{T}_loss_rate_{position_type}'] = 100 - dic[f'{T}_win_rate_{position_type}']
    dic[f'{T}_avg_win_return_{position_type}'] = avg_winners * 100
    dic[f'{T}_avg_loss_return_{position_type}'] = avg_losers * 100
    dic[f'{T}_win_over_loss_ratio_{position_type}'] = avg_winners / abs(avg_losers) if avg_losers != 0 else np.nan
    
def closed_position_analysis(df ,dic , stock_list , start_date , end_date , T , position_type)->None:
    search_df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
    valid_dates = search_df['date'].sort_values().unique()
    winners , losers = [] , []
    for s in stock_list:
        prev_date = valid_dates[0]
        for d in valid_dates[1:]:
            if s not in get_stocks_at_date(search_df , d):
               avg_cost , market_price = search_df[(search_df['date'] == prev_date) & (search_df['ISIN_code'] == s)][['average_cost','market_price']].values[0] 
               perc_change = (market_price-avg_cost) / avg_cost
               if perc_change < 0:
                  losers.append((s , perc_change))
               else:
                  winners.append((s , perc_change))
               break
            prev_date = d
    register_closed_opened_position_analytics(df , dic , winners , losers , T , position_type)

def opened_position_analysis(df ,dic , stock_list , start_date , end_date , T , position_type)->None:
    search_df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
    recent_df = df[df['date'] == end_date]
    valid_dates = search_df['date'].sort_values().unique()
    winners , losers = [] , []
    for s in stock_list:
        for d in valid_dates:
            if s in get_stocks_at_date(search_df , d):
               avg_cost = search_df[(search_df['date'] == d) & (search_df['ISIN_code'] == s)]['average_cost'].values[0] 
               market_price = recent_df[(recent_df['ISIN_code'] == s)]['market_price'].values[0]
               perc_change = (market_price-avg_cost) / avg_cost
               if perc_change < 0:
                  losers.append((s , perc_change))
               else:
                  winners.append((s , perc_change))
               break
    register_closed_opened_position_analytics(df , dic , winners , losers , T , position_type)
    
def common_stocks_analysis(df ,dic , stock_list , start_date , end_date , T)->None:
    lower_df = df[df['date'] == start_date]
    upper_df = df[df['date'] == end_date]
    upper_df.columns = [f'curr_{c}' for c in upper_df.columns]
    lower_df.columns = [f'prev_{c}' for c in lower_df.columns]
    merged_df = pd.merge(lower_df , upper_df ,left_on='prev_ISIN_code' , right_on='curr_ISIN_code' , how='inner')
    temp_dic = {}
    for stock in stock_list:
        curr_stock = merged_df[(merged_df['prev_ISIN_code'] == stock)]
        temp_dic[stock] = []
        if curr_stock.empty:
            print('SomeThing Wrong Is Happening!')
            continue
        prev_quantity , curr_quantity = curr_stock[['prev_quantity/faceValue' , 'curr_quantity/faceValue']].values[0]
        prev_nav , curr_nav = curr_stock[['prev_percentage_to_net_asset' , 'curr_percentage_to_net_asset']].values[0]
        prev_price , curr_price = curr_stock[['prev_market_price' , 'curr_market_price']].values[0]
        diff_quantity = curr_quantity - prev_quantity
        diff_nav = curr_nav - prev_nav
        price_change_perc = (curr_price - prev_price) / prev_price * 100
        market_value_change_perc = ((curr_price * curr_quantity) - (prev_price * prev_quantity)) / (prev_price * prev_quantity) * 100
        temp_dic[stock] = [('prev_quantity' , prev_quantity) , ('curr_quantity' , curr_quantity) , ('diff_quantity' , diff_quantity) ,
                            ('prev_nav' , prev_nav) , ('curr_nav' , curr_nav) , ('diff_nav' , diff_nav) ,
                            ('prev_price' , prev_price) , ('curr_price' , curr_price) , ('price_change_perc' , price_change_perc),
                            ('market_value_change_perc' , market_value_change_perc)]
    dic[f'{T}_common_stocks_analytics'] = temp_dic


def change_in_portfolio_stocks(df , dic)->dict:
    time_period = ['1W' , '2W' , '3W' , '1M' , '3M' , '6M' , '1Y']
    for T in time_period:
        curr_date = dic['last_date']
        prev_date = subtract_T_from_date(curr_date , T)
        valid_prev_date = get_valid_date(dic['dates'] , prev_date)
        curr_stocks = set(get_stocks_at_date(df , curr_date))
        prev_stocks = set(get_stocks_at_date(df , valid_prev_date))
        if prev_date < dic['dates'][0]:
            dic[f'{T}_added_stocks'] = np.nan
            dic[f'{T}_removed_stocks'] = np.nan
            dic[f'{T}_common_stocks'] = np.nan
            closed_position_analysis(df ,dic , [] , valid_prev_date , curr_date , T , 'closed_analytics')
            opened_position_analysis(df ,dic , [] , valid_prev_date , curr_date , T , 'opened_analytics')
            common_stocks_analysis(df ,dic , [] , valid_prev_date , curr_date , T)
            continue
        added_stocks = curr_stocks - prev_stocks
        removed_stocks = prev_stocks - curr_stocks
        common_stocks = curr_stocks & prev_stocks
        dic[f'{T}_added_stocks'] = added_stocks
        dic[f'{T}_removed_stocks'] = removed_stocks
        dic[f'{T}_common_stocks'] = common_stocks
        closed_position_analysis(df ,dic , removed_stocks , valid_prev_date , curr_date , T , 'closed_analytics')
        opened_position_analysis(df ,dic , added_stocks , valid_prev_date , curr_date , T , 'opened_analytics')
        common_stocks_analysis(df ,dic , common_stocks , valid_prev_date , curr_date , T)
    return dic


def top_and_worst_performers(df , dic , K = 5)->None:
    df['total_cost'] = df['average_cost'] * df['quantity/faceValue']
    df['stock_price_change'] = (df['market_price'] - df['average_cost']) / df['average_cost']
    df['current_to_book_difference'] = df['market_value'] - df['total_cost']
    sorted_df_by_perc = df[['ISIN_code','stock_price_change']].sort_values(by = 'stock_price_change').copy()
    sorted_df_by_value = df[['ISIN_code','current_to_book_difference']].sort_values(by = 'current_to_book_difference').copy()
    sorted_worst_k_by_percentage_change = sorted_df_by_perc.iloc[ : K].values
    sorted_top_k_by_percentage_change = sorted_df_by_perc.iloc[-K : ].values
    sorted_worst_k_by_value_change = sorted_df_by_value.iloc[ : K].values
    sorted_top_k_by_value_change = sorted_df_by_value.iloc[-K : ].values  
    dic[f'worst_{K}_by_percentage_change'] = sorted_worst_k_by_percentage_change
    dic[f'top_{K}_by_percentage_change'] = sorted_top_k_by_percentage_change[::-1]
    dic[f'worst_{K}_by_value_change'] = sorted_worst_k_by_value_change
    dic[f'top_{K}_by_value_change'] = sorted_top_k_by_value_change[::-1]


def sector_allocation(df , dic)->None:
    grouped_data = df.groupby('sector').agg({
        'percentage_to_net_asset': 'sum',
        'P/L': 'sum',
        'CTRB': 'sum'
    }).reset_index().sort_values(by = 'CTRB' , ascending = False).values
    dic_sector_allocation = {row[0]: row[1:] for row in grouped_data}
    dic['sector_asset_allocation'] = dic_sector_allocation 


def asset_allocation(df , dic , N_holdings = 20)->None:
    asset_allocation = df.sort_values(by = 'CTRB' , ascending = False).iloc[ : N_holdings][['ISIN_code', 'percentage_to_net_asset' , 'P/L' , 'CTRB']].values
    dic_asset_allocation = {row[0]: row[1:] for row in asset_allocation}
    dic[f'top_{N_holdings}_holding'] = dic_asset_allocation 

def recent_portfolio_performance(df , dic , K = 5)->dict:
    curr_portfolio = df[df['date'] == dic['last_date']]
    top_and_worst_performers(curr_portfolio , dic , K)
    sector_allocation(curr_portfolio , dic)
    asset_allocation(curr_portfolio , dic)
    return dic

def merge_and_clean_with_egx_weight(portfolio_df, egx_weight_df):
    merged_df = portfolio_df[['ISIN_code','name_of_the_instrument', 'percentage_to_net_asset']].merge(egx_weight_df[['كود الترقيم الدولى' , 'كود رويترز' , 'الوزن النسبى (%)']], left_on = 'ISIN_code' , right_on = 'كود الترقيم الدولى' , how = 'outer')
    merged_df['stock_name'] = merged_df['name_of_the_instrument'].replace('nan', np.nan).fillna(merged_df['كود رويترز'])
    merged_df['ISIN'] = merged_df['ISIN_code'].replace('nan', np.nan).fillna(merged_df['كود الترقيم الدولى'])
    merged_df['benchmark_egx_weight'] = merged_df['الوزن النسبى (%)'].fillna(0) / 100
    merged_df['portfolio_weight'] = merged_df['percentage_to_net_asset'].fillna(0)
    return merged_df[['ISIN' , 'stock_name' , 'portfolio_weight' , 'benchmark_egx_weight']]

def active_shares(df , egx_weight , dic , K = 10):
    def fetch_top_diff_stocks(merged_df , K) -> list[dict]:
        values = []
        for ind , row in merged_df.sort_values(by = 'abs_weight_diff' , ascending = False).iloc[ : K][['ISIN' , 'stock_name' ,'portfolio_weight' ,'benchmark_egx_weight' , 'weight_diff']].iterrows():
            values.append(row.to_dict())
        return values
    last_date = df['date'].max()
    merged_df = merge_and_clean_with_egx_weight(df[df['date'] == last_date] , egx_weight)
    merged_df['weight_diff'] = merged_df['portfolio_weight'] - merged_df['benchmark_egx_weight']
    merged_df['abs_weight_diff'] = abs(merged_df['weight_diff'])
    top_k_by_diff = fetch_top_diff_stocks(merged_df , K)
    dic[f'top_{K}_by_weight_diff'] = top_k_by_diff
    dic['active_shares'] = merged_df['abs_weight_diff'].sum() / 2 *100
    return dic

def portfolio_sector_weight_and_return(df, dic)->None:
    # 1. Calculate each stock's return 
    # Note: Assuming return is (market_price - avg_cost) / avg_cost as you did in top_and_worst_performers
    # If calculating for a specific month, you would use (end_price - start_price) / start_price instead.
    choosed_date = dic['dates'][-2:]
    hold_df = df[df['date'].isin(choosed_date)].copy()
    hold_df = hold_df.sort_values(by = ['ISIN_code' , 'date'])
    hold_df['prev_market_price'] = hold_df.groupby('ISIN_code')['market_price'].shift(1)
    hold_df['stock_return'] = (hold_df['market_price'] - hold_df['prev_market_price']) / hold_df['prev_market_price']
    
    
    # 2. Calculate the stock's contribution to the overall portfolio return
    hold_df['contribution'] = hold_df['percentage_to_net_asset'] * hold_df['stock_return']
    
    # 3. Group by sector to get the total sector weight and total sector contribution
    sector_df = hold_df.groupby('sector').agg(
        portfolio_sector_weight=('percentage_to_net_asset', 'sum'),
        portfolio_sector_contribution=('contribution', 'sum')
    ).reset_index()
    
    # 4. Sector Return = Sector Contribution / Sector Weight
    # (Adding 1e-12 safely prevents division by zero if a sector has 0 weight)
    '''
    momken tbos ll portfolio sector return mn perspective elly hwa lw el sector da 3ml 10% contribution b just a 50% weight yb2a keda da ==
    10% / 50% == 0.2 == 20% bardo lw 3ml 10% contribution b just a 10% weight yb2a keda da ==
    10% / 10% == 1 == 100%
    dh elly 3mlo el sector nfso on micro perspective 3ala el sector mesh 3ala level el portfolio as a whole 
    '''
    sector_df['portfolio_sector_return'] = sector_df['portfolio_sector_contribution'] / (sector_df['portfolio_sector_weight'] + 1e-12)
    
    # 5. Clean up and store the resulting DataFrame in your dictionary
    sector_df = sector_df.drop(columns=['portfolio_sector_contribution'])
    dic['portfolio_sector_stats'] = sector_df
    
def ewma_volatility(dic, lambda_=0.94, trading_days=252):
    port_returns = np.array([r for _, r in dic['portfolio_growth_return_daily']])
    bench_returns = np.array([r for _, r in dic['benchmark_egx_daily_return']])
    # Seed both estimates with the first observation
    mu_ewma   = port_returns[0]          # initial mean estimate = first return
    port_variance  = 0.0                 # no variance information at day 0
    for r in port_returns[1:]:
        # Step 1: compute deviation from the PREVIOUS mean estimate (no look-ahead)
        demeaned_shock = (r - mu_ewma) ** 2
        # Step 2: update variance using the demeaned shock
        port_variance = lambda_ * port_variance + (1 - lambda_) * demeaned_shock
        # Step 3: update mean AFTER variance, so next iteration uses updated mean
        mu_ewma  = lambda_ * mu_ewma  + (1 - lambda_) * r
    
    mu_ewma   = bench_returns[0]          # initial mean estimate = first return
    bench_variance = 0.0
    for r in bench_returns[1:]:
        # Step 1: compute deviation from the PREVIOUS mean estimate (no look-ahead)
        demeaned_shock = (r - mu_ewma) ** 2
        # Step 2: update variance using the demeaned shock
        bench_variance = lambda_ * bench_variance + (1 - lambda_) * demeaned_shock
        # Step 3: update mean AFTER variance, so next iteration uses updated mean
        mu_ewma  = lambda_ * mu_ewma  + (1 - lambda_) * r
    
    dic['portfolio_ewma_volatility'] = np.sqrt(port_variance * trading_days) * 100
    dic['benchmark_ewma_volatility'] = np.sqrt(bench_variance * trading_days) * 100
    return dic


# sector_allocation -> 1.7%  + stock_selection -> 2.5% + interaction -> 0.8%  == alpha == 5%
def brinson_attribution(df , dic)->dict:        
    portfolio_sector_weight_and_return(df , dic)
    portfolio_df = dic['portfolio_sector_stats']
    egx_df = dic['benchmark_egx_sector_stats']
    
    # 1. Combine portfolio and benchmark data
    full_df = pd.merge(portfolio_df, egx_df, on='sector', how='outer').fillna(0)
    
    # 2. Extract columns into simple variables for the formulas
    Wp = full_df['portfolio_sector_weight']
    Wb = full_df['benchmark_sector_weight']
    Rp = full_df['portfolio_sector_return']
    Rb = full_df['benchmark_sector_return']
    
    # 3. Calculate total benchmark return (weighted average of benchmark sector returns)
    total_benchmark_return = (Wb * Rb).sum()
    
    # 4. Allocation Effect (Brinson-Fachler)
    full_df['allocation_effect'] = (Wp - Wb) * (Rb - total_benchmark_return)
    
    # 5. Selection Effect
    full_df['selection_effect'] = Wb * (Rp - Rb)
    
    # 6. Interaction Effect
    full_df['interaction_effect'] = (Wp - Wb) * (Rp - Rb)
    
    # 7. Total Value Added
    full_df['total_effect'] = full_df['allocation_effect'] + full_df['selection_effect'] + full_df['interaction_effect']
    
    # 8. Save to dictionary
    dic['total_active_return'] = full_df['total_effect'].sum()
    dic['total_allocation_effect'] = full_df['allocation_effect'].sum()
    dic['total_selection_effect'] = full_df['selection_effect'].sum()
    dic['total_interaction_effect'] = full_df['interaction_effect'].sum()
    dic['brinson_attribution_df'] = full_df
    
    return dic

def time_series_analysis(df, dic, MAR=0 , RF = 0)->dict:
        
    data_port = dic['portfolio_growth_return_daily']
    tmp_port = pd.DataFrame(data_port, columns=['date', 'portfolio_return'])
    tmp_port['date'] = pd.to_datetime(tmp_port['date'])
    tmp_port = tmp_port.sort_values(by='date')

    data_egx = dic['benchmark_egx_daily_return']
    tmp_egx = pd.DataFrame(data_egx, columns=['date', 'benchmark_egx_return'])
    tmp_egx['date'] = pd.to_datetime(tmp_egx['date'])
    tmp_egx = tmp_egx.sort_values(by='date')
    
    # Daily target return based on Minimum Acceptable Return (MAR)
    daily_target = (1 + MAR) ** (1 / 252) - 1
    daily_rf = (1 + RF) ** (1 / 252) - 1
    # Standard Rolling Metrics (Sharpe)
    tmp_port['portfolio_rolling_mean'] = tmp_port['portfolio_return'].rolling(window=22 , min_periods=1).mean()
    tmp_port['portfolio_rolling_std'] = tmp_port['portfolio_return'].rolling(window=22 , min_periods=1).std()
    tmp_port['portfolio_rolling_sharpe'] = (tmp_port['portfolio_rolling_mean'] - daily_rf) / tmp_port['portfolio_rolling_std'] * (252**0.5)

    
    tmp_egx['benchmark_egx_rolling_mean'] = tmp_egx['benchmark_egx_return'].rolling(window=22 , min_periods=1).mean()
    tmp_egx['benchmark_egx_rolling_std'] = tmp_egx['benchmark_egx_return'].rolling(window=22 , min_periods=1).std()
    tmp_egx['benchmark_egx_rolling_sharpe'] = (tmp_egx['benchmark_egx_rolling_mean'] - daily_rf) / tmp_egx['benchmark_egx_rolling_std'] * (252**0.5)

    # Rolling Sortino Metric (Downside Deviation)
    # Isolate returns that fell below the daily target
    portfolio_downside = np.where(tmp_port['portfolio_return'] < daily_target, tmp_port['portfolio_return'] - daily_target, 0)
    egx_downside = np.where(tmp_egx['benchmark_egx_return'] < daily_target, tmp_egx['benchmark_egx_return'] - daily_target, 0)
    
    # Create a temporary column to calculate the rolling average of the squared downside
    tmp_port['portfolio_downside_sq'] = portfolio_downside ** 2
    tmp_port['portfolio_rolling_downside_std'] = np.sqrt(tmp_port['portfolio_downside_sq'].rolling(window=22 , min_periods=1).mean())    
    tmp_port['portfolio_rolling_sortino'] = (tmp_port['portfolio_rolling_mean'] - daily_target) / (tmp_port['portfolio_rolling_downside_std'] + 1e-12) * (252**0.5)
    
    tmp_egx['benchmark_egx_downside_sq'] = egx_downside ** 2
    tmp_egx['benchmark_egx_rolling_downside_std'] = np.sqrt(tmp_egx['benchmark_egx_downside_sq'].rolling(window=22 , min_periods=1).mean())    
    tmp_egx['benchmark_egx_rolling_sortino'] = (tmp_egx['benchmark_egx_rolling_mean'] - daily_target) / (tmp_egx['benchmark_egx_rolling_downside_std'] + 1e-12) * (252**0.5)

    # Clean up intermediate columns
    tmp_port = tmp_port.drop(columns=['portfolio_downside_sq'])
    dic['portfolio_time_series_analysis'] = tmp_port.dropna()
    
    # Clean up intermediate columns
    tmp_egx = tmp_egx.drop(columns=['benchmark_egx_downside_sq'])
    dic['benchmark_egx_time_series_analysis'] = tmp_egx.dropna()
    
    return dic

def calculate_var_cvar(df, dic) -> dict:
    # calculate var and cvar for the portfolio
    portf_daily_returns = [growth for date, growth in dic.get('portfolio_growth_return_daily', [])]
    if len(portf_daily_returns) == 0:
        return dic
    
    # ── 1. Historical Simulation ──
    hist_var_95 = np.percentile(portf_daily_returns, 5)
    hist_cvar_95 = np.mean([r for r in portf_daily_returns if r <= hist_var_95])
    hist_var_99 = np.percentile(portf_daily_returns, 1)
    hist_cvar_99 = np.mean([r for r in portf_daily_returns if r <= hist_var_99])
    
    dic['portfolio_historical_VaR_95'] = hist_var_95 * 100
    dic['portfolio_historical_CVaR_95'] = hist_cvar_95 * 100
    dic['portfolio_historical_VaR_99'] = hist_var_99 * 100
    dic['portfolio_historical_CVaR_99'] = hist_cvar_99 * 100

    # calculate var and cvar for the benchmark
    egx_daily_returns = [r for _, r in dic.get('benchmark_egx_daily_return' , [])]
    if  len(egx_daily_returns) == 0:
        return dic
    
    # ── 1. Historical Simulation ──
    hist_var_95 = np.percentile(egx_daily_returns, 5)
    hist_cvar_95 = np.mean([r for r in egx_daily_returns if r <= hist_var_95])
    hist_var_99 = np.percentile(egx_daily_returns, 1)
    hist_cvar_99 = np.mean([r for r in egx_daily_returns if r <= hist_var_99])
    
    dic['benchmark_historical_VaR_95'] = hist_var_95 * 100
    dic['benchmark_historical_CVaR_95'] = hist_cvar_95 * 100
    dic['benchmark_historical_VaR_99'] = hist_var_99 * 100
    dic['benchmark_historical_CVaR_99'] = hist_cvar_99 * 100
    return dic

def dummy_net_assets(df): # remove it later
    df['net_assets'] = df['market_price'] * df['quantity/faceValue']
    df['net_assets'] = df.groupby('date')['net_assets'].transform('sum')
    return df

def wallet_input_path(wallet_id: str) -> Path:
    return SCRIPT_DIR / wallet_id / "portfolio_data.csv"


def wallet_output_path(wallet_id: str) -> Path:
    return OUTPUT_DIR / f"{wallet_id}_output_analytics.json"


def build_wallet_analytics(wallet_id: str) -> dict:
    """Run the unchanged analytics pipeline for one configured wallet."""
    if wallet_id not in WALLET_IDS:
        raise ValueError(f"Unsupported wallet '{wallet_id}'.")

    portfolio_path = wallet_input_path(wallet_id)
    if not portfolio_path.is_file():
        raise FileNotFoundError(
            f"Portfolio input is unavailable for {wallet_id}: {portfolio_path}"
        )

    global egx, memo
    df = pd.read_csv(portfolio_path)
    df = dummy_net_assets(df)
    df['date'] = pd.to_datetime(df['date'])
    df['sector'] = df['ISIN_code'].apply(
        lambda x: np.random.choice(
            [
                'Technology', 'Financials', 'Consumer Discretionary',
                'Industrials', 'Energy', 'Materials', 'Utilities',
                'Real Estate', 'Consumer Staples', 'Healthcare',
                'Telecommunications',
            ]
        )
    )
    egx = pd.read_csv(BENCHMARK_PATH)
    egx['Date'] = pd.to_datetime(egx['Date'])
    egx_weight = pd.read_csv(BENCHMARK_WEIGHTS_PATH)
    memo = {}
    dic = {}
    rf_rate = 0.20
    mar_rate = 0.20
    functions = [
        total_return,
        time_weighted_return,
        get_right_egx_dates,
        get_benchmark_daily_return,
        backward_3_months_return,
        growth_last_n_days,
        get_exposure_and_cash,
        calculate_volatility,
        max_drawdown_last_n,
        max_drawdown_for_index_last_n,
        get_periodic_return,
        risk_analysis,
        calculate_beta,
        benchmark_monthly_return,
        portfolio_monthly_return,
        change_in_portfolio_stocks,
        recent_portfolio_performance,
        # brinson_attribution,
        time_series_analysis,
        calculate_var_cvar,
        ewma_volatility,
        active_shares,
    ]

    for func in functions:
        signature = inspect.signature(func)
        kwargs = {}
        if 'df' in signature.parameters:
            kwargs['df'] = df
        if 'egx' in signature.parameters:
            kwargs['egx'] = egx
        if 'dic' in signature.parameters:
            kwargs['dic'] = dic
        if 'RF' in signature.parameters:
            kwargs['RF'] = rf_rate
        if 'MAR' in signature.parameters:
            kwargs['MAR'] = mar_rate
        if 'egx_weight' in signature.parameters:
            kwargs['egx_weight'] = egx_weight
        print(f"[{wallet_id}] Running {func.__name__}...")
        func(**kwargs)

    return dic


def generate_wallet_output(wallet_id: str) -> Path:
    """Generate one wallet-specific JSON output from its portfolio input."""
    analytics = build_wallet_analytics(wallet_id)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = wallet_output_path(wallet_id)
    with output_path.open('w', encoding='utf-8') as file:
        json.dump(analytics, file, cls=CustomJSONEncoder, indent=4)
    return output_path


def generate_wallet_outputs(wallet_ids: tuple[str, ...]) -> list[dict[str, str]]:
    """Generate all requested wallets and retain failures for the final report."""
    results = []
    for wallet_id in wallet_ids:
        try:
            output_path = generate_wallet_output(wallet_id)
        except (FileNotFoundError, ValueError, OSError, pd.errors.ParserError) as exc:
            results.append({"wallet_id": wallet_id, "status": "unavailable", "detail": str(exc)})
            continue
        except Exception as exc:
            results.append({"wallet_id": wallet_id, "status": "failed", "detail": str(exc)})
            continue
        results.append({"wallet_id": wallet_id, "status": "generated", "output_path": str(output_path)})
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate wallet-specific portfolio analytics JSON files.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--wallet", choices=WALLET_IDS, help="Generate analytics for one wallet.")
    group.add_argument("--all", action="store_true", help="Generate analytics for every configured wallet.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    wallet_ids = WALLET_IDS if args.all else (args.wallet or "MASR41",)
    results = generate_wallet_outputs(wallet_ids)
    failures = 0
    for result in results:
        if result["status"] == "generated":
            print(f"[{result['wallet_id']}] generated {result['output_path']}")
        else:
            failures += 1
            print(f"[{result['wallet_id']}] {result['status']}: {result['detail']}")
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())


'''
how to read egx weight from egyptian stock exchange 
import pandas as pd

# 1. Read the HTML file (pretending to be .xls)
file_path = xyz
tables = pd.read_html(file_path)

# 2. Extract the dataframe
df = tables[0]

# 3. Save it to a new CSV file
csv_output_path = abc

# index=False prevents pandas from writing row numbers into the file
# encoding='utf-8-sig' ensures Arabic text works perfectly in Excel
df.to_csv(csv_output_path, index=False, encoding='utf-8-sig')

print("Successfully converted to CSV!")

'''
