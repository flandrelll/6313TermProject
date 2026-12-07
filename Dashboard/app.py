#%%
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from plotly.subplots import make_subplots
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings

st.set_page_config(page_title='Electricity Price Forecasting', page_icon='⚡', layout='wide')
DATA_DIR = Path(__file__).resolve().parent / 'data'
PRICE = 'DE_LU_price_day_ahead'
LABELS = {PRICE: 'Electricity Price (EUR/MWh)',
          'DE_LU_load_actual_entsoe_transparency': 'Load (MW)',
          'DE_LU_wind_generation_actual': 'Wind Generation (MW)',
          'DE_LU_solar_generation_actual': 'Solar Generation (MW)',
          'temperature': 'Temperature (°C)'}
# Fixed colour per model so every chart uses the same colour for the same model
MODEL_COLORS = {'BJ-8':'#CC3311','SARIMA':'#0077BB','Seasonal Naive':'#009988',
                'ARMA':'#EE7733','ARIMA':'#33BBEE','Holt-Winters':'#AA3377',
                'Average':'#BBBBBB','Naive':'#777777','Drift':'#999933','SES':'#555555'}
ACTUAL_COLOR = '#8096ad'
METRIC_COLS = ['MSE','RMSE','MAE','Error Mean','Error Variance']

@st.cache_data
def load_data():
    def read(name):
        d = pd.read_csv(DATA_DIR / name, index_col=0)
        d.index = pd.to_datetime(d.index, utc=True)
        return d.sort_index()
    return (read('historical_data.csv'), read('fixed_predictions.csv'),
            read('rolling_predictions.csv'), pd.read_csv(DATA_DIR / 'model_metrics.csv'))

try:
    historical, fixed, rolling, metrics = load_data()
except Exception as e:
    st.error(f'Unable to load dashboard data: {e}')
    st.stop()
train = historical[historical.Dataset == 'Training']
test = historical[historical.Dataset == 'Testing']
variables = historical.select_dtypes(include='number').columns.tolist()

#%%
def format_figure(fig, height=420, time_axis=False, slider=False):
    fig.update_layout(height=height, margin=dict(l=20,r=20,t=40 if fig.layout.title.text else 25,b=20),
                      hovermode='x unified', legend=dict(orientation='h', y=1.02, x=1, xanchor='right'))
    if time_axis:
        fig.update_layout(dragmode='zoom')
        fig.update_yaxes(fixedrange=True)
        fig.update_xaxes(fixedrange=False)
        if slider:
            fig.update_xaxes(rangeslider_visible=True, rangeslider_thickness=.08)
    return fig

def line_chart(data, title, ylabel, slider=True, colors=None):
    fig = go.Figure()
    for col in data.columns:
        fig.add_trace(go.Scattergl(x=data.index,y=data[col],name=col,mode='lines',
                                   line=dict(width=1.2,color=(colors or {}).get(col))))
    fig.update_layout(title=title,xaxis_title='Time (UTC)',yaxis_title=ylabel)
    return format_figure(fig,time_axis=True,slider=slider)

@st.cache_data
def correlations(series, lag):
    return acf(series,nlags=lag,fft=True), pacf(series,nlags=lag,method='ld')

def gpac_table(acf_values, j_max=10, k_max=10):

    gpac = np.full((j_max, k_max), np.nan)

    for j in range(j_max):

        for k in range(1, k_max + 1):

            denominator = np.zeros((k, k))

            for row in range(k):
                for col in range(k):

                    lag = abs(j + row - col)
                    denominator[row, col] = acf_values[lag]

            numerator = denominator.copy()

            for row in range(k):
                numerator[row, -1] = acf_values[j + row + 1]

            det_den = np.linalg.det(denominator)
            det_num = np.linalg.det(numerator)

            if abs(det_den) > 1e-12:
                gpac[j, k - 1] = det_num / det_den

    return pd.DataFrame(
        gpac,
        index=range(j_max),
        columns=range(1, k_max + 1)
    )


def correlation_plot(values,n,title):
    bound=1.96/np.sqrt(n)
    fig=go.Figure(go.Bar(x=np.arange(len(values)),y=values,marker_color='steelblue'))
    fig.add_hrect(y0=-bound,y1=bound,fillcolor='steelblue',opacity=.15,line_width=0)
    fig.add_hline(y=0,line_color='gray')
    fig.update_layout(title=title,xaxis_title='Lag (hours)',yaxis_title='Correlation',showlegend=False,bargap=.65)
    fig.update_xaxes(range=[-.5,len(values)-.5])
    return format_figure(fig,340)

@st.cache_data
def stationarity_tests(series):
    a=adfuller(series); k=kpss(series,regression='c',nlags='auto')
    return pd.DataFrame({'Test':['ADF','KPSS'],'Statistic':[a[0],k[0]],'p-value':[a[1],k[1]],
        'Conclusion':['Reject unit root' if a[1]<.05 else 'Fail to reject unit root',
                      'Reject stationarity' if k[1]<.05 else 'Fail to reject stationarity']})

@st.cache_data
def compute_stl(series,period):
    r=STL(series,period=period,robust=False).fit()
    return pd.DataFrame({'Observed':series,'Trend':r.trend,'Seasonality':r.seasonal,'Residual':r.resid})

def calculate_metrics(actual,predicted):
    e=np.asarray(actual)-np.asarray(predicted); mse=np.mean(e**2)
    return {'MSE':mse,'RMSE':np.sqrt(mse),'MAE':np.mean(np.abs(e)),
            'Error Mean':e.mean(),'Error Variance':e.var(ddof=1) if len(e)>1 else np.nan}

@st.cache_data(show_spinner=False)
def fit_order(y, order, seasonal, horizon):
    # Fit SARIMAX on the chosen training window and forecast from the end of training
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        # Undifferenced models need a constant, otherwise forecasts decay to 0 instead of the mean
        trend='c' if order[1]+seasonal[1]==0 else 'n'
        r=SARIMAX(y.values,order=order,seasonal_order=seasonal,trend=trend).fit(disp=False,maxiter=200)
    skip=order[1]+seasonal[1]*seasonal[3]          # drop start-up residuals from differencing
    resid=pd.Series(r.resid[skip:],index=y.index[skip:])
    fc=r.get_forecast(horizon); ci=fc.conf_int(alpha=.05)
    lb=acorr_ljungbox(resid,lags=[24,48],model_df=order[0]+order[2]+seasonal[0]+seasonal[2])
    return {'aic':r.aic,'bic':r.bic,'resid':resid,'fitted':pd.Series(r.fittedvalues[skip:],index=y.index[skip:]),
            'forecast':fc.predicted_mean,'lower':ci[:,0],'upper':ci[:,1],
            'params':pd.DataFrame({'Estimate':r.params,'Std. Error':r.bse},index=r.param_names),
            'ar_roots':r.arroots,'ma_roots':r.maroots,'lb':lb,'converged':r.mle_retvals.get('converged',True)}

def order_label(kind,o,so):
    base=f'({o[0]},{o[1]},{o[2]})'
    return f'ARMA({o[0]},{o[2]})' if kind=='ARMA' else f'ARIMA{base}' if kind=='ARIMA' else f'SARIMA{base}({so[0]},{so[1]},{so[2]}){so[3]}'

def root_plot(ar,ma):
    # Inverse roots: inside the unit circle = stationary (AR) / invertible (MA)
    t=np.linspace(0,2*np.pi,300); fig=go.Figure(go.Scatter(x=np.cos(t),y=np.sin(t),mode='lines',line=dict(color='gray',dash='dot'),name='Unit circle',hoverinfo='skip'))
    for roots,name,sym,color in [(ar,'AR (poles)','x','#CC3311'),(ma,'MA (zeros)','circle-open','#0077BB')]:
        if len(roots):
            inv=1/np.asarray(roots)
            fig.add_trace(go.Scatter(x=inv.real,y=inv.imag,mode='markers',name=name,marker=dict(symbol=sym,size=10,color=color,line=dict(width=2)),
                                     hovertemplate='|z| = %{customdata:.3f}<extra>'+name+'</extra>',customdata=np.abs(inv)))
    fig.update_layout(xaxis=dict(range=[-1.3,1.3],title='Real',scaleanchor='y'),yaxis=dict(range=[-1.3,1.3],title='Imaginary'))
    return format_figure(fig,380)

def metric_table(df):
    # Consistent 2-decimal formatting; best (lowest) RMSE highlighted
    cols=[c for c in METRIC_COLS if c in df.columns]
    styled=df.style.format({c:'{:,.2f}' for c in cols})
    if 'RMSE' in df.columns and len(df)>1:
        styled=styled.highlight_min(subset=['RMSE'],color='#d4edda')
    st.dataframe(styled,hide_index=True,width='stretch')

#%%
st.title('Electricity Price Forecasting')
st.markdown('**Germany–Luxembourg Electricity Market**  \nDATS 6313 — Time Series Analysis | Fall 2026')
with st.sidebar:
    st.header('Project Information')
    st.markdown('**Author:** Ruofei (Sophia) Du  \n**University:** The George Washington University  \n**Instructor:** Professor Jafari')
    st.divider()
    st.markdown('**Data Sources**\n- [Open Power System Data](https://open-power-system-data.org/)\n- [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)')
    st.markdown('**Evaluation Protocol**\n- Chronological 80/20 split\n- Fixed-origin forecasting\n- Rolling 24-hour forecasting')
    st.info('Historical test-set predictions, not live market forecasts.')

pages=['Overview','Exploratory Analysis','Model Order Explorer','Model Comparison','Forecast Explorer']
# Note: st.tabs runs all tabs on every rerun.
tab1, tab2, tab_order, tab3, tab4 = st.tabs(pages)

#%%
with tab1:
    st.header('Research Overview')
    best=metrics[metrics.Protocol=='Rolling 24-Hour'].sort_values('RMSE').iloc[0]
    c=st.columns(4)
    c[0].metric('Total Observations',f'{len(historical):,}')
    c[1].metric('Training Observations',f'{len(train):,}',help='First 80% of the hourly series')
    c[2].metric('Testing Observations',f'{len(test):,}',help='Last 20% of the hourly series')
    c[3].metric(f'Best Rolling RMSE ({best.Model})',f'{best.RMSE:.2f}',
                help='BJ-8 uses realized future load as input (conditional forecast).' if best.Model=='BJ-8' else None)
    c1,c2=st.columns(2)
    with c1.container(border=True):
        st.markdown('#### Research Objective\nThis project investigates day-ahead electricity price forecasting using statistical time series models and Box–Jenkins system identification.')
    with c2.container(border=True):
        st.markdown('#### Key Findings\n- Strong daily and weekly seasonal patterns.\n- Additive STL reconstructs better than shifted multiplicative STL.\n- Long fixed-origin SARIMA and BJ-8 forecasts drift substantially.\n- BJ-8 has the lowest rolling RMSE, conditional on realized future load.\n- Residual diagnostic limitations remain.')
    st.subheader('Historical Electricity Prices')
    dates=st.date_input('Select date range',value=(historical.index.min().date(),historical.index.max().date()),min_value=historical.index.min().date(),max_value=historical.index.max().date())
    selected=historical
    if len(dates)==2:
        selected=historical[(historical.index.date>=dates[0])&(historical.index.date<=dates[1])]
    if selected.empty:
        st.warning('No observations in the selected date range.')
    else:
        fig=go.Figure()
        for label,color in [('Training','#4477AA'),('Testing','#EE7733')]:
            d=selected[selected.Dataset==label]
            fig.add_trace(go.Scattergl(x=d.index,y=d[PRICE],mode='lines',name=label,line=dict(color=color,width=1)))
        if selected.index.min()<=test.index[0]<=selected.index.max():
            fig.add_vline(x=test.index[0].timestamp()*1000,line_dash='dash',line_color='gray')
        fig.update_layout(xaxis_title='Time (UTC)',yaxis_title=LABELS[PRICE])
        st.plotly_chart(format_figure(fig,time_axis=True,slider=True),width='stretch')
        st.caption(f'Train/test split: {test.index[0]} | Hourly observations')
    with st.expander('Dataset Summary'):
        st.dataframe(historical[variables].rename(columns=LABELS).describe().T.style.format('{:,.2f}'),width='stretch')

#%%
with tab2:
    st.header('Exploratory Time Series Analysis')
    with st.container(border=True):
        c1,c2=st.columns(2)
        variable=c1.selectbox('Select variable',variables,index=variables.index(PRICE),format_func=lambda x:LABELS.get(x,x))
        transformation=c2.selectbox('Transformation',['Original','First Difference','Seasonal Difference (24)','First + Seasonal Difference'])
        st.caption('Training data only. Selections apply to Series, Stationarity and GPAC; STL always uses the original price.')
    series=train[variable].copy()
    if transformation=='First Difference': series=series.diff()
    elif transformation=='Seasonal Difference (24)': series=series.diff(24)
    elif transformation=='First + Seasonal Difference': series=series.diff().diff(24)
    series=series.dropna()
    label=LABELS.get(variable,variable)
    s1,s2,s3,s4=st.tabs(['Series & ACF/PACF','Stationarity','Correlation & STL','GPAC'])
    with s1:
        st.plotly_chart(line_chart(series.to_frame(label),'',label),width='stretch')
        st.caption('Drag horizontally to zoom; the y-axis remains fixed.')
        max_lag=st.slider('Maximum lag (hours)',24,336,168,24,help='Controls both ACF and PACF plots below.')
        a,p=correlations(series,max_lag)
        c1,c2=st.columns(2)
        c1.plotly_chart(correlation_plot(a,len(series),'ACF'),width='stretch')
        c2.plotly_chart(correlation_plot(p,len(series),'PACF'),width='stretch')
        st.caption('Shaded regions: approximate 95% white-noise reference bounds.')
    with s2:
        tests=stationarity_tests(series)
        st.dataframe(tests.style.format({'Statistic':'{:.4f}','p-value':'{:.4f}'}),hide_index=True,width='stretch')
        st.caption('5% significance level. ADF tests the unit-root null; KPSS tests the stationarity null. KPSS p-values may be bounded by its reference table.')
        st.markdown('##### Expanding Mean and Variance')
        c1,c2=st.columns(2)
        c1.plotly_chart(line_chart(series.expanding().mean().to_frame('Expanding Mean'),'Expanding Mean','Mean',False),width='stretch')
        c2.plotly_chart(line_chart(series.expanding().var().to_frame('Expanding Variance'),'Expanding Variance','Variance',False),width='stretch')
    with s3:
        st.markdown('##### Pearson Correlation Matrix')
        corr=train[variables].rename(columns=LABELS).corr()
        st.plotly_chart(format_figure(px.imshow(corr,text_auto='.2f',color_continuous_scale='RdBu_r',zmin=-1,zmax=1,aspect='auto'),450),width='stretch')
        st.markdown('##### STL Decomposition — Electricity Price')
        period=st.selectbox('Seasonal period',[24,168],format_func=lambda x:f'{x} hours — '+('Daily' if x==24 else 'Weekly'))
        components=compute_stl(train[PRICE],period)
        r=components.Residual
        c1,c2=st.columns(2)
        c1.metric('Strength of Trend',f'{max(0,1-np.var(r)/np.var(components.Trend+r)):.4f}')
        c2.metric('Strength of Seasonality',f'{max(0,1-np.var(r)/np.var(components.Seasonality+r)):.4f}')
        fig=make_subplots(rows=4,cols=1,shared_xaxes=True,subplot_titles=list(components.columns),vertical_spacing=.07)
        for i,col in enumerate(components.columns,1):
            fig.add_trace(go.Scattergl(x=components.index,y=components[col],mode='lines',name=col,line=dict(width=1,color='#4477AA')),row=i,col=1)
        fig.update_layout(showlegend=False)
        st.plotly_chart(format_figure(fig,750,time_axis=True),width='stretch')
        st.caption('The report uses a 24-hour period; weekly STL is additional interactive exploration.')

    with s4:
        stride=st.radio('GPAC lag spacing',[1,24],format_func=lambda n:'Ordinary GPAC' if n==1 else 'Seasonal GPAC (24 hours)',horizontal=True)
        g=gpac_table(acf(series,nlags=20*stride,fft=True)[::stride],10,10)
        st.plotly_chart(format_figure(px.imshow(g,text_auto='.2f',color_continuous_scale='RdBu_r',zmin=-1,zmax=1,aspect='auto',labels={'x':'k','y':'j'}),520),width='stretch')
        st.caption('Selected training series and transformation. Blank cells indicate near-singular denominators.')

#%%
with tab_order:
    st.header('Model Order Explorer')
    st.caption('Fit ARMA / ARIMA / SARIMA with any order on a recent training window and see how the fit, residuals and roots change.')
    REPORT={'ARMA':((2,0,1),(0,0,0,0)),'ARIMA':((1,1,0),(0,0,0,0)),'SARIMA':((1,1,0),(0,1,1,24))}
    with st.container(border=True):
        c1,c2,c3=st.columns([2,1,1])
        kind=c1.radio('Model family',['ARMA','ARIMA','SARIMA'],horizontal=True,key='order_kind')
        weeks=c2.selectbox('Training window',[2,4,8],index=1,format_func=lambda w:f'Last {w} weeks')
        horizon=c3.selectbox('Forecast horizon',[24,48,168,720],index=2,format_func=lambda h:{168:'1 week',720:'30 days'}.get(h,f'{h} hours'))
        ro,rso=REPORT[kind]
        cols=st.columns(6)
        p=cols[0].number_input('p (AR)',0,5,ro[0],key=f'p_{kind}')
        d=cols[1].number_input('d',0,2,ro[1],key=f'd_{kind}',disabled=(kind=='ARMA'))
        q=cols[2].number_input('q (MA)',0,5,ro[2],key=f'q_{kind}')
        if kind=='SARIMA':
            P=cols[3].number_input('P (seasonal AR)',0,2,rso[0],key='P_s'); D=cols[4].number_input('D',0,1,rso[1],key='D_s'); Q=cols[5].number_input('Q (seasonal MA)',0,2,rso[2],key='Q_s')
        else: P=D=Q=0
        if kind=='ARMA': d=0
        order=(int(p),int(d),int(q)); seasonal=(int(P),int(D),int(Q),24 if kind=='SARIMA' else 0)
        st.caption(f'Report model for this family: **{order_label(kind,ro,rso)}** (defaults). Seasonal period s = 24.')
    requested=(kind,order,seasonal,weeks,horizon)
    if st.button('Fit Model',type='primary'):
        try:
            with st.spinner('Fitting model…'):
                result=fit_order(train[PRICE].iloc[-weeks*168:],order,seasonal,horizon)
            st.session_state.active_fit=(requested,result)
        except Exception as e:
            st.error(f'Model fit failed: {e}')
    if 'active_fit' not in st.session_state:
        st.info('Choose an order and click Fit Model.')
    else:
        config,res=st.session_state.active_fit
        if config!=requested:
            st.info('Settings changed. Click Fit Model to update results.')
        kind,order,seasonal,weeks,horizon=config
        y=train[PRICE].iloc[-weeks*168:]
        label=order_label(kind,order,seasonal)
        actual=test[PRICE].iloc[:horizon]; err=actual.values-res['forecast']; rmse=float(np.sqrt(np.mean(err**2)))
        lb_p=res['lb'].lb_pvalue.iloc[0]
        st.subheader(label+(' — report-selected order' if (order,seasonal)==REPORT[kind] else ''))
        c=st.columns(4)
        c[0].metric('AIC',f"{res['aic']:,.1f}"); c[1].metric('BIC',f"{res['bic']:,.1f}")
        c[2].metric(f'Test RMSE ({horizon} h)',f'{rmse:.2f}',help='Fixed-origin forecast from the end of training.')
        c[3].metric('Ljung–Box p (lag 24)',f'{lb_p:.3f}',delta='Fail to reject' if lb_p>=.05 else 'autocorrelated',delta_color='normal' if lb_p>=.05 else 'inverse')
        if not res['converged']: st.warning('The optimiser did not fully converge; treat this fit with caution.')
        # session history: keep each fit's forecast so different orders can be overlaid
        hist=st.session_state.setdefault('order_hist_v4',{})
        key=f'{label} | {weeks}w | {horizon}h'
        hist[key]={'Model':label,'Window':f'{weeks} weeks','Horizon':f'{horizon} h','AIC':res['aic'],'BIC':res['bic'],'RMSE':rmse,'LB p (24)':lb_p,
                   '_fc':np.asarray(res['forecast']),'_weeks':weeks,'_h':horizon}
        st.subheader('Fit and Forecast')
        c1,c2,c3=st.columns([1,2.2,.8])
        show_ci=c3.toggle('95% interval',value=True,help='Interval for the current order only.')
        span=c1.selectbox('Training history shown',[72,168,len(y)],index=1,format_func=lambda n:{72:'Last 72 hours',168:'Last week'}.get(n,f'Whole window ({weeks} weeks)'))
        # Report model of this family is always available as a baseline; other orders come from this session
        rk=order_label(kind,*REPORT[kind]); rkey=f'{rk} | {weeks}w | {horizon}h'
        others=[k for k,v in hist.items() if k!=key and v.get('_weeks')==weeks and v.get('_h')==horizon and '_fc' in v]
        overlay=c2.multiselect('Compare with other orders (same window and horizon)',others,default=[rkey] if rkey in others else [],
                               format_func=lambda k:f"{hist[k]['Model']}  (RMSE {hist[k]['RMSE']:.2f})")
        show=y.iloc[-span:]; fig=go.Figure()
        fig.add_trace(go.Scattergl(x=show.index,y=show,name='Actual price',mode='lines',line=dict(color=ACTUAL_COLOR,width=1.3)))
        fv=res['fitted'].iloc[-span:]
        fig.add_trace(go.Scattergl(x=fv.index,y=fv,name='One-step fitted',mode='lines',line=dict(color='#EE7733',width=1.1,dash='dot')))
        fig.add_trace(go.Scatter(x=actual.index,y=actual,name='Actual price',showlegend=False,mode='lines',line=dict(color=ACTUAL_COLOR,width=1.6)))
        if show_ci:
            fig.add_trace(go.Scatter(x=np.r_[actual.index,actual.index[::-1]],y=np.r_[res['upper'],res['lower'][::-1]],fill='toself',fillcolor='rgba(0,119,187,.13)',line=dict(width=0),name='95% interval',hoverinfo='skip'))
        palette=['#888888','#AA3377','#009988','#EE7733','#CCBB44','#33BBEE']
        for i,k in enumerate(overlay):
            fig.add_trace(go.Scatter(x=actual.index,y=hist[k]['_fc'],name=hist[k]['Model'],mode='lines',line=dict(color=palette[i%len(palette)],width=1.6,dash='dash')))
        fig.add_trace(go.Scatter(x=actual.index,y=res['forecast'],name=f'{label} (current)',mode='lines',line=dict(color='#0077BB',width=2.2)))
        fig.add_vline(x=test.index[0].timestamp()*1000,line_dash='dash',line_color='gray')
        fig.add_annotation(x=test.index[0].timestamp()*1000,y=1.02,yref='paper',text='forecast origin',showarrow=False,xanchor='left',font=dict(size=11,color='gray'))
        # y-range from prices and point forecasts only, so a very wide interval does not flatten the plot
        vals=np.concatenate([show.values,actual.values,np.asarray(res['forecast'])]+[hist[k]['_fc'] for k in overlay])
        lo,hi=np.nanmin(vals),np.nanmax(vals); pad=.08*(hi-lo)
        fig.update_layout(xaxis_title='Time (UTC)',yaxis_title='Price (EUR/MWh)',yaxis_range=[lo-pad,hi+pad])
        fig=format_figure(fig,480,time_axis=True,slider=True); fig.update_layout(legend=dict(y=1.08,x=0,xanchor='left'),margin=dict(t=70))
        st.plotly_chart(fig,width='stretch')
        if overlay:
            rows=[{'Model':f'{label} (current)','RMSE':rmse,'MAE':float(np.mean(np.abs(err)))}]+\
                 [{'Model':hist[k]['Model'],'RMSE':hist[k]['RMSE'],'MAE':float(np.mean(np.abs(actual.values-hist[k]['_fc'])))} for k in overlay]
            metric_table(pd.DataFrame(rows).sort_values('RMSE'))
        st.caption('Left of the dashed line: training data with one-step fitted values. Right: multi-step forecasts from the end of training against the actual test prices. '
                   'Change p/q and click Fit Model to add more orders to the comparison list.')
        c1,c2=st.columns(2)
        with c1:
            st.markdown('##### Residual ACF')
            lag=st.slider('Lags',24,168,72,24,key='order_lag')
            st.plotly_chart(correlation_plot(acf(res['resid'],nlags=lag,fft=True),len(res['resid']),''),width='stretch')
            st.caption('Spikes at 24, 48, … mean daily seasonality is not yet captured.')
        with c2:
            st.markdown('##### Zero–Pole Plot (inverse roots)')
            st.plotly_chart(root_plot(res['ar_roots'],res['ma_roots']),width='stretch')
            st.caption('Inside the unit circle = stationary (AR) / invertible (MA). A pole and zero close together suggest cancellation, i.e. the order may be too high.')
        with st.expander('Estimated parameters'):
            st.dataframe(res['params'].style.format('{:.4f}'),width='stretch')
        st.subheader('Orders tried this session')
        board=pd.DataFrame([{k:v for k,v in r.items() if not k.startswith('_')} for r in hist.values()])
        st.dataframe(board.style.format({'AIC':'{:,.1f}','BIC':'{:,.1f}','RMSE':'{:.2f}','LB p (24)':'{:.3f}'}),hide_index=True,width='stretch')
        if st.button('Clear history'): st.session_state.order_hist_v4={}; st.session_state.pop('active_fit',None); st.rerun()
        st.info('These fits use a short recent window for speed, so coefficients and errors differ from the full-sample models in the report. Compare AIC/BIC only between converged models fitted on the same window and differencing. Test RMSE is educational only; do not revise report model selection.')

#%%
with tab3:
    st.header('Forecast Model Comparison')
    with st.container(border=True):
        c1,c2=st.columns(2)
        protocol=c1.radio('Forecasting protocol',['Fixed-Origin','Rolling 24-Hour'],index=1,horizontal=True,key='protocol_compare')
        metric=c2.selectbox('Evaluation metric',['RMSE','MSE','MAE'])
    comparison=metrics[metrics.Protocol==protocol].sort_values(metric)
    best=comparison.iloc[0]
    c1,c2,c3=st.columns(3)
    c1.metric('Best Model',best.Model); c2.metric(f'Lowest {metric}',f'{best[metric]:.2f}'); c3.metric('Models Compared',len(comparison))
    c1,c2=st.columns([3,2])
    with c1:
        log_x=st.toggle('Log scale',value=(protocol=='Fixed-Origin' and metric=='MSE'),
                        help='Useful when a few models (e.g. fixed-origin SARIMA/BJ-8) dominate the scale.')
        fig=px.bar(comparison,x=metric,y='Model',orientation='h',color='Model',color_discrete_map=MODEL_COLORS,text_auto='.2f',log_x=log_x)
        fig.update_layout(showlegend=False,yaxis=dict(autorange='reversed'),yaxis_title=None,
                          xaxis_title=f'{metric} '+('((EUR/MWh)²)' if metric=='MSE' else '(EUR/MWh)'))
        st.plotly_chart(format_figure(fig,460),width='stretch')
    with c2:
        st.markdown('##### Detailed Performance Metrics')
        metric_table(comparison[['Model','MSE','RMSE','MAE']])
        st.caption('Green: lowest RMSE. SES ≈ Naive because the fitted smoothing level α ≈ 1.')
        st.download_button('Download Model Metrics',comparison.to_csv(index=False),'model_comparison.csv','text/csv')
    with st.expander('Full metrics (including error mean and variance)'):
        metric_table(comparison.drop(columns='Protocol'))
    st.subheader(f'Fixed-Origin vs. Rolling {metric}')
    common=metrics.groupby('Model').Protocol.nunique()
    fig=px.bar(metrics[metrics.Model.isin(common[common==2].index)],x='Model',y=metric,color='Protocol',barmode='group',
               color_discrete_map={'Fixed-Origin':'#BBBBBB','Rolling 24-Hour':'#0077BB'},log_y=log_x)
    fig.update_layout(xaxis_title=None)
    st.plotly_chart(format_figure(fig,420),width='stretch')
    with st.expander('Interpretation notes'):
        st.markdown('- The two protocols use different historical information; differences are not solely improvements in model structure.\n'
                    '- BJ-8 uses realized future load as input (conditional forecasting).\n'
                    '- Rolling evaluation was explored after observing fixed-origin drift.')

#%%
with tab4:
    st.header('Interactive Forecast Explorer')
    with st.container(border=True):
        c1,c2=st.columns(2)
        protocol=c1.radio('Forecasting protocol',['Fixed-Origin','Rolling 24-Hour'],index=1,horizontal=True,key='protocol_explorer')
        predictions=fixed if protocol=='Fixed-Origin' else rolling
        models=[c for c in predictions.columns if c!='Actual']
        selected=c2.multiselect('Select forecast models',models,default=[m for m in ['BJ-8','SARIMA'] if m in models])
        c1,c2=st.columns(2)
        start=c1.select_slider('Start of display window (UTC)',options=list(range(len(predictions))),value=0,format_func=lambda x:predictions.index[x].strftime('%Y-%m-%d %H:%M'))
        window=c2.selectbox('Display window',[24,48,168,720,len(predictions)],index=2,format_func=lambda x:{24:'24 hours',48:'48 hours',168:'1 week',720:'30 days'}.get(x,'All remaining observations'))
    if not selected:
        st.warning('Select at least one model.')
    else:
        subset=predictions.iloc[start:start+window]
        st.caption(f'Displayed observations: {len(subset):,} | {subset.index[0]} to {subset.index[-1]}')
        fig=go.Figure(go.Scattergl(x=subset.index,y=subset.Actual,name='Actual Price',mode='lines',line=dict(color=ACTUAL_COLOR,width=2)))
        for model in selected:
            fig.add_trace(go.Scattergl(x=subset.index,y=subset[model],name=model,mode='lines',line=dict(width=1.8,dash='dash',color=MODEL_COLORS.get(model))))
        fig.update_layout(xaxis_title='Time (UTC)',yaxis_title='Price (EUR/MWh)')
        st.subheader('Actual vs. Predicted Electricity Prices')
        st.plotly_chart(format_figure(fig,480,time_axis=True,slider=True),width='stretch')
        st.subheader('Performance in Selected Window')
        local=pd.DataFrame([{'Model':m,**calculate_metrics(subset.Actual,subset[m])} for m in selected]).sort_values('RMSE')
        metric_table(local)
        st.caption('Metrics use the selected display window, not the plot zoom range.')
        st.subheader('Forecast Error Analysis')
        errors=pd.DataFrame({m:subset.Actual-subset[m] for m in selected})
        c1,c2=st.columns(2)
        fig=line_chart(errors,'Errors over time','Actual − Predicted (EUR/MWh)',slider=False,colors=MODEL_COLORS)
        fig.add_hline(y=0,line_dash='dash',line_color='gray')
        c1.plotly_chart(fig,width='stretch')
        fig=go.Figure()
        for m in selected: fig.add_trace(go.Histogram(x=errors[m],name=m,opacity=.6,nbinsx=40,marker_color=MODEL_COLORS.get(m)))
        fig.update_layout(title='Error distribution',barmode='overlay',xaxis_title='Forecast Error (EUR/MWh)',yaxis_title='Frequency')
        c2.plotly_chart(format_figure(fig),width='stretch')
        st.download_button('Download Selected Predictions',subset[['Actual']+selected].to_csv(),'selected_predictions.csv','text/csv')
    st.caption('Rolling predictions combine consecutive 24-hour blocks, not a single multi-day forecast.' if protocol=='Rolling 24-Hour' else 'All fixed-origin predictions originate at the end of training; changing the display window does not change the forecast origin.')

st.divider()
st.caption('Ruofei (Sophia) Du | DATS 6313 Final Term Project | The George Washington University | Fall 2026')
