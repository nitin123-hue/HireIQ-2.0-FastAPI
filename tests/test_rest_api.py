"""Real backend integration tests using the original trained model."""
import pytest
from fastapi.testclient import TestClient
from backend.main import app, buckets
from backend import db

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setenv("HIREIQ_DB",str(tmp_path/"test.sqlite3"))
    monkeypatch.setenv("HIREIQ_AUTH_RATE_LIMIT","100")
    buckets.clear()
    with TestClient(app) as c:
        yield c

def account(c,name):
    auth={"username":name,"password":"test-pass-123"}
    assert c.post("/v1/auth/register",json=auth).status_code==201
    r=c.post("/v1/auth/login",json=auth)
    assert r.status_code==200,r.text
    return {"Authorization":"Bearer "+r.json()["access_token"]}

def test_auth_history_isolation(client):
    assert client.get("/health").json()["status"]=="ok"
    assert client.get("/v1/history").status_code==401
    a=account(client,"alice")
    b=account(client,"bob")
    assert client.post("/v1/auth/register",json={"username":"alice","password":"test-pass-123"}).status_code==409
    data={"label":"Test role","candidate_count":2,"top_score":75,"matched_skills":["python"],"missing_skills":["sql"]}
    r=client.post("/v1/history",headers=a,json=data)
    assert r.status_code==201,r.text
    item=r.json()["id"]
    assert len(client.get("/v1/history",headers=a).json())==1
    assert client.get("/v1/history",headers=b).json()==[]
    assert client.delete(f"/v1/history/{item}",headers=b).status_code==404
    assert client.patch(f"/v1/history/{item}",headers=a,json={"label":"Renamed"}).status_code==200
    assert client.put(f"/v1/history/{item}",headers=a,json={**data,"top_score":80}).status_code==200
    assert client.get("/v1/history",headers=a).json()[0]["summary"]["top_score"]==80
    assert client.delete(f"/v1/history/{item}",headers=a).status_code==204
    assert client.post("/v1/auth/logout",headers=a).status_code==204
    assert client.get("/v1/history",headers=a).status_code==401

def test_real_model_and_uploads(client):
    a=account(client,"modeluser")
    response=client.get("/v1/config",headers=a)
    assert response.status_code==200,response.text
    assert response.json()["sample_count"]==450
    r=client.post("/v1/parse-resume",headers=a,files={"file":("cv.txt",b"Python and SQL")})
    assert r.json()["text"]=="Python and SQL"
    r=client.post("/v1/upload-resumes",headers=a,files=[("files",("one.txt",b"Experienced Python SQL developer")),("files",("two.txt",b"Graphic design and Photoshop"))])
    assert r.status_code==200,r.text
    candidates=r.json()["candidates"]
    assert len(candidates)==2
    r=client.post("/v1/rank-candidates",headers=a,json={"job_description":"Python SQL developer","candidates":candidates})
    assert r.status_code==200,r.text[:1000]
    results=r.json()["ranked_results"]
    assert len(results)==2 and results[0]["rank"]==1
    assert results[0]["percentage"]>=results[1]["percentage"]
    r=client.post("/v1/analyze",headers=a,json={"resume":"Python SQL developer","job_description":"Python SQL developer"})
    assert r.status_code==200,r.text
    assert 0<=r.json()["percentage"]<=100
    assert client.post("/v1/rank-candidates",headers=a,json={"job_description":"Python"}).status_code==422
    assert client.post("/v1/extract-skills",headers=a,json={"text":"Python SQL"}).status_code==200
    assert client.get("/v1/evaluation",headers=a).status_code==200
    assert client.post("/v1/feedback",headers=a,json={"matched_skills":[],"missing_skills":["sql"]}).status_code==503

def test_rate_limit(client,monkeypatch):
    a=account(client,"ratelimit")
    monkeypatch.setenv("HIREIQ_RATE_LIMIT","2")
    assert client.get("/v1/history",headers=a).status_code==200
    assert client.get("/v1/history",headers=a).status_code==200
    r=client.get("/v1/history",headers=a)
    assert r.status_code==429 and "Retry-After" in r.headers
