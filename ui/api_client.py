"""HTTP client with session-local response reuse and friendly errors."""
import hashlib
import json
import os
import requests
import streamlit as st

BASE_URL=os.getenv("HIREIQ_API_URL","http://127.0.0.1:8000").rstrip("/")

class APIError(Exception):
    def __init__(self,message,status=0):
        super().__init__(message)
        self.status=status

def request(method,path,**kwargs):
    token=st.session_state.get("api_token")
    headers={"Authorization":f"Bearer {token}"} if token else {}
    try:
        response=requests.request(method,BASE_URL+path,headers=headers,timeout=(5,180),**kwargs)
        if response.status_code>=400:
            try:
                detail=response.json().get("detail","Request failed")
                if isinstance(detail,list):
                    detail="; ".join(str(e.get("msg","Invalid input")) for e in detail)
            except ValueError:
                detail="Request failed"
            if response.status_code==429:
                detail=f"{detail} Retry after {response.headers.get('Retry-After','a short wait')} seconds."
            raise APIError(f"{response.status_code}: {detail}",response.status_code)
        return response.json() if response.status_code!=204 else None
    except requests.RequestException as exc:
        raise APIError("Cannot reach HireIQ API. Start the backend first (python -m uvicorn backend.main:app).") from exc

def cached(method,path,payload=None,files=None):
    h=hashlib.sha256(json.dumps([method,path,payload],sort_keys=True).encode())
    for field,(name,data) in files or []:
        h.update(name.encode()); h.update(hashlib.sha256(data).digest())
    cache=st.session_state.setdefault("api_cache",{})
    key=h.hexdigest()
    if key not in cache:
        if len(cache)>=8:
            cache.pop(next(iter(cache)))
        kwargs={}
        if payload is not None: kwargs["json"]=payload
        if files is not None: kwargs["files"]=files
        cache[key]=request(method,path,**kwargs)
    return cache[key]

def safe_call(method,path,**kwargs):
    try:
        return request(method,path,**kwargs)
    except APIError as e:
        st.error(str(e))
        if e.status==401:
            st.session_state.pop("api_token",None)
            st.session_state.pop("api_cache",None)
            if st.button("Return to login"):
                st.rerun()
        st.stop()

def safe_cached(method,path,**kwargs):
    try:
        return cached(method,path,**kwargs)
    except APIError as e:
        st.error(str(e))
        if e.status==401:
            st.session_state.pop("api_token",None)
            st.session_state.pop("api_cache",None)
            if st.button("Return to login"):
                st.rerun()
        st.stop()

def login_panel():
    if st.session_state.get("api_token"):
        with st.sidebar:
            st.caption("Connected to HireIQ REST API")
            if st.button("Log out",key="rest_logout"):
                try: request("POST","/v1/auth/logout")
                except APIError as e:
                    st.warning(str(e))
                    return
                st.session_state.clear()
                st.rerun()
        return
    st.title("HireIQ — Sign in")
    st.caption("Create a local account on first use. Your original NLP engine runs on the API server.")
    mode=st.radio("Account",["Sign in","Create account"],horizontal=True)
    with st.form("rest_login"):
        username=st.text_input("Username")
        password=st.text_input("Password",type="password",help="At least 10 characters")
        submitted=st.form_submit_button(mode)
    if submitted:
        try:
            creds={"username":username,"password":password}
            if mode=="Create account":
                request("POST","/v1/auth/register",json=creds)
            token=request("POST","/v1/auth/login",json=creds)["access_token"]
            st.session_state.clear()
            st.session_state["api_token"]=token
            st.rerun()
        except APIError as e:
            st.error(str(e))
    st.stop()
