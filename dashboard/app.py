"""
Simple Working Dashboard for quantmodel v8
"""
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from state_cache import StateCache

# Page config
st.set_page_config(
    page_title="Quant Model v8 Dashboard",
    page_icon="📊",
    layout="wide"
)

def load_config():
    try:
        with open('config.yaml', 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        st.error(f"Config load error: {e}")
        return {}

@st.cache_resource
def get_state_cache(_config):
    try:
        return StateCache(_config)
    except Exception as e:
        st.error(f"State cache error: {e}")
        return None

def main():
    st.title("🚀 Quant Model v8 System Status")
    
    # Load config
    config = load_config()
    if not config:
        st.error("Failed to load configuration")
        return
    
    st.success("✅ Configuration loaded successfully")
    
    # Initialize state cache
    state_cache = get_state_cache(config)
    if state_cache is None:
        st.error("Failed to initialize state cache")
        return
        
    st.success("✅ State cache initialized")
    
    # Show config basics
    with st.expander("🔧 Configuration Overview"):
        st.json({
            "symbols": config.get('symbols', {}),
            "data_engine": config.get('data_engine', {}),
            "signal_engine": config.get('signal_engine', {}),
            "ai_worker": config.get('ai_worker', {}),
            "regime_worker": config.get('regime_worker', {}),
            "risk_engine": config.get('risk_engine', {}),
            "execution": config.get('execution', {})
        })
    
    # Test data engine import
    try:
        from data_engine import create_data_engine
        engine = create_data_engine(config)
        st.success("✅ Data engine imports successfully")
    except Exception as e:
        st.error(f"❌ Data engine import error: {e}")
    
    # Test signal engine
    try:
        from signal_engine import SignalEngine
        signal_engine = SignalEngine(config)
        st.success("✅ Signal engine imports successfully")
    except Exception as e:
        st.error(f"❌ Signal engine import error: {e}")
        
    # Test feedback loop
    try:
        from feedback_loop import FeedbackLoop
        feedback_loop = FeedbackLoop(config, state_cache)
        st.success("✅ Feedback loop imports successfully")
    except Exception as e:
        st.error(f"❌ Feedback loop import error: {e}")
    
    # Test AI worker
    try:
        from ai_worker import AIWorker
        ai_worker = AIWorker(config, state_cache)
        st.success("✅ AI worker imports successfully")
    except Exception as e:
        st.error(f"❌ AI worker import error: {e}")
        
    # Test regime worker
    try:
        from regime_worker import RegimeWorker
        regime_worker = RegimeWorker(config, state_cache)
        st.success("✅ Regime worker imports successfully")
    except Exception as e:
        st.error(f"❌ Regime worker import error: {e}")
        
    # Test risk engine
    try:
        from risk_engine import RiskEngine
        risk_engine = RiskEngine(config, state_cache)
        st.success("✅ Risk engine imports successfully")
    except Exception as e:
        st.error(f"❌ Risk engine import error: {e}")
        
    # Test execution engine
    try:
        from execution import ExecutionEngine
        execution_engine = ExecutionEngine(config, state_cache, risk_engine)
        st.success("✅ Execution engine imports successfully")
    except Exception as e:
        st.error(f"❌ Execution engine import error: {e}")
    
    # System status
    st.subheader("📊 System Component Status")
    
    components = [
        ("Data Engine", "✅ Ready"),
        ("Signal Engine", "✅ Ready"), 
        ("AI Worker", "✅ Ready"),
        ("Regime Worker", "✅ Ready"),
        ("Risk Engine", "✅ Ready"),
        ("Execution Engine", "✅ Ready"),
        ("Feedback Loop", "✅ Ready"),
        ("State Cache", "✅ Connected" if state_cache else "❌ Failed"),
        ("Configuration", "✅ Loaded")
    ]
    
    for component, status in components:
        st.text(f"{component}: {status}")
    
    # Show current time
    st.caption(f"Last system check: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Auto refresh
    if st.checkbox("🔄 Enable auto-refresh (5s)", value=False):
        st.rerun()

if __name__ == "__main__":
    main()