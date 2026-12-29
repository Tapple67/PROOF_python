"""모의 면접 — AI 답을 그대로 믿지 않고 확인하는지 본다. (DB · Gemini · 임베딩 모델 없이)"""

import asyncio
import json
import sys
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.gemini import GeminiError
from interview import Repository, Service
from interview.Controller import router
from interview.import_questions import embedding_text, load_rows, to_row
from interview.Service import FoundKeyword, GradedPoint, JudgedPoint

app = FastAPI()
app.include_router(router)
client = TestClient(app)

SOURCES = {
    "COVER_LETTER": "스프링부트로 결제 서버를 만들었습니다.\nRedis를 캐시로 써서 조회를 줄였습니다.",
    "PORTFOLIO": "JPA의 N+1 문제를\nfetch join으로 해결했습니다.",
}
TECHNOLOGIES = ["C", "JPA", "Redis", "Spring Boot"]


def found(technology, keyword, sentence, source="COVER_LETTER"):
    return FoundKeyword(technology=technology, keyword=keyword, source=source, sentence=sentence)


def judged(index, verdict, quote="", note="설명"):
    return JudgedPoint(index=index, verdict=verdict, quote=quote, note=note)


def reply(monkeypatch, *answers):
    """Gemini가 차례로 돌려줄 답. 예외를 넣거나 답이 모자라면 실패한 것으로 본다. 남은 답을 돌려준다."""
    remaining = list(answers)

    async def fake(contents, *, schema, **kwargs):
        answer = remaining.pop(0) if remaining else GeminiError("답이 없음")
        if isinstance(answer, Exception):
            raise answer
        return schema.model_validate(answer)

    monkeypatch.setattr(Service, "generate_parsed", fake)
    return remaining


# ---- 등록
def test_파일의_키워드를_채점_기준으로_저장한다():
    row = to_row({"id": "A", "technology": "C++", "question": "[C++] RAII란?", "answer": "답", "keywords": ["소멸자", "소멸자 "]})
    assert (row["code"], row["category"], row["question"]) == ("A", "C++", "RAII란?")
    assert (row["keywords"], row["key_points"]) == (["C++"], ["소멸자"])


def test_빈_값이나_겹치는_id는_등록하지_않는다(tmp_path):
    item = {"id": "A", "technology": "C", "question": "질문", "answer": "답", "keywords": ["기준"]}
    with pytest.raises(ValueError, match="A: 비어 있는 값 keywords"):
        to_row({**item, "keywords": [" "]})
    path = tmp_path / "q.json"
    path.write_text(json.dumps([item, item]), encoding="utf-8")
    with pytest.raises(ValueError, match="겹치는"):
        load_rows(path)


def test_벡터는_기술과_질문과_채점_기준으로_만든다():
    row = to_row({"id": "A", "technology": "JPA", "question": "[JPA] 질문?", "answer": "답", "keywords": ["기준1", "기준2"]})
    assert embedding_text(row) == "JPA: 질문? 기준1, 기준2"


# ---- 키워드
def test_자료에_있는_문장과_준비된_기술만_남긴다():
    items = [
        found("spring boot", "스프링부트", "스프링부트로 결제 서버를 만들었습니다."),
        found("JPA", "JPA", "JPA의 N+1 문제를 fetch join으로 해결했습니다."),  # 줄바꿈이 달라도 찾고, 출처를 바로잡는다
        found("Redis", "Redis", "Redis로 분산 락을 구현했습니다."),  # 자료에 없는 문장
        found("Redis", "Memcached", "Redis를 캐시로 써서 조회를 줄였습니다."),  # 문장에 없는 키워드
        found("Kafka", "결제", "스프링부트로 결제 서버를 만들었습니다."),  # 질문이 없는 기술
    ]
    cleaned = Service.clean_keywords(items, SOURCES, TECHNOLOGIES)
    assert [(k.technology, k.source) for k in cleaned] == [("Spring Boot", "COVER_LETTER"), ("JPA", "PORTFOLIO")]


def test_공고에_나온_기술을_먼저_묻는다():
    items = [found("C", "C", "C"), found("Redis", "Redis", "Redis"), found("Spring Boot", "스프링부트", "스프링부트")]
    assert list(Service.group_by_technology(items, "CSS와 C++ 경험, 스프링부트 우대")) == ["Spring Boot", "C", "Redis"]


def test_기술마다_돌아가며_고르고_모자라면_있는_만큼만_고른다(monkeypatch):
    questions = {"JPA": [1, 2], "Redis": [3]}
    fake_model = SimpleNamespace(encode_query=lambda text: text)
    monkeypatch.setitem(sys.modules, "embedding.service.utils", SimpleNamespace(model=fake_model))
    monkeypatch.setattr(Repository, "find_questions", lambda technology, vector: [
        {"id": id, "question": "질문", "key_points": []} for id in questions[technology]])
    groups = Service.group_by_technology([found("JPA", "JPA", "JPA"), found("Redis", "Redis", "Redis")], "")

    # 첫 번째 후보는 가장 가까운 질문이고, 다른 자리의 첫 번째 후보는 들어가지 않는다.
    def ids(count):
        return [(k.technology, [q["id"] for q in found]) for k, found in Service.pick_questions(groups, count, set())]

    assert ids(2) == [("JPA", [1, 2]), ("Redis", [3])]
    assert ids(10) == [("JPA", [1]), ("Redis", [3]), ("JPA", [2])]


def test_후보는_정해진_개수까지만_준다(monkeypatch):
    fake_model = SimpleNamespace(encode_query=lambda text: text)
    monkeypatch.setitem(sys.modules, "embedding.service.utils", SimpleNamespace(model=fake_model))
    monkeypatch.setattr(Repository, "find_questions", lambda technology, vector: [
        {"id": id, "question": "질문", "key_points": []} for id in range(20)])
    [(_, candidates)] = Service.pick_questions({"JPA": [found("JPA", "JPA", "JPA")]}, 1, set())
    assert [q["id"] for q in candidates] == list(range(Service.CANDIDATE_COUNT))


def test_최근에_받은_질문은_다른_질문이_모자랄_때만_쓴다(monkeypatch):
    fake_model = SimpleNamespace(encode_query=lambda text: text)
    monkeypatch.setitem(sys.modules, "embedding.service.utils", SimpleNamespace(model=fake_model))
    monkeypatch.setattr(Repository, "find_questions", lambda technology, vector: [
        {"id": id, "question": "질문", "key_points": []} for id in [1, 2, 3, 4]])
    [(_, candidates)] = Service.pick_questions({"JPA": [found("JPA", "JPA", "JPA")]}, 1, {1, 3})
    assert [q["id"] for q in candidates] == [2, 4, 1, 3]


@pytest.mark.parametrize(("text", "usable"), [
    ("캐시를 쓰셨을 텐데, 어떻게 지우나요?", False),
    ("장애를 겪으셨을 것 같은데 어떻게 하셨나요?", False),
    ("캐시를 쓰셨는데, 만약 지울 때 느려진다면 어떻게 하시겠어요?", True),
])
def test_하지_않은_일을_짐작하는_질문은_쓰지_않는다(text, usable):
    assert Service._usable(text, {"question": "질문", "key_points": ["비동기 삭제"]}, "") is usable


@pytest.mark.parametrize(("text", "usable"), [
    ("데이터 신선도는 어떻게 관리하나요?", False),  # 채점 기준의 한 단어만 나와도 정답이 드러난다
    ("Unlink를 아시나요?", False),
    ("전역 상태를 직접 관리하면 무엇을 처리하나요?", True),
    ("캐시를 쓰셨네요. 만료는 어떻게 정하나요?", True),  # 두 글자 단어는 흔해서 보지 않는다
    ("스케줄러를 만드셨네요. 무엇을 처리하나요?", True),  # 자료에 있던 말
])
def test_채점_기준의_용어가_새로_나오면_쓰지_않는다(text, usable):
    original = {"question": "질문", "key_points": ["신선도와 재검증", "UNLINK 사용", "만료 시간", "스케줄러 분리"]}
    assert Service._usable(text, original, "스케줄러를 만들었습니다.") is usable


# ---- 후보 고르기
def choose(monkeypatch, *ids):
    """후보 [1, 9], [2, 9]인 두 자리에서 Gemini가 ids를 골랐을 때 나오는 질문"""
    def question(id):
        return {"id": id, "question": f"원래 질문 {id}", "key_points": ["기준"]}

    keyword = found("JPA", "JPA", "JPA")
    reply(monkeypatch, generated("새 질문 A", "새 질문 B", ids=ids), *checks({}, {}))
    picked = [(keyword, [question(1), question(9)]), (keyword, [question(2), question(9)])]
    return [(q.question_id, q.text) for q in asyncio.run(Service.write_questions(picked, time.monotonic() + 100))]


def test_고른_후보와_새_질문을_쓴다(monkeypatch):
    assert choose(monkeypatch, 9, 2) == [(9, "새 질문 A"), (2, "새 질문 B")]


@pytest.mark.parametrize("id", [0, 2, 77])
def test_후보에_없는_질문을_고르면_가장_가까운_질문을_그대로_쓴다(monkeypatch, id):
    assert choose(monkeypatch, id, 2) == [(1, "원래 질문 1"), (2, "새 질문 B")]


def test_같은_질문을_두_번_고르면_뒤쪽은_가장_가까운_질문을_쓴다(monkeypatch):
    assert choose(monkeypatch, 9, 9) == [(9, "새 질문 A"), (2, "원래 질문 2")]


# ---- 질문 API
def prepare_questions(monkeypatch, sources=SOURCES):
    monkeypatch.setattr(Repository, "load_sources", lambda ids: sources)
    monkeypatch.setattr(Repository, "load_technologies", lambda: TECHNOLOGIES)
    monkeypatch.setattr(Repository, "load_posting_text", lambda *args: "")
    monkeypatch.setattr(Repository, "load_recent_question_ids", lambda *args: set())
    monkeypatch.setattr(Service, "pick_questions", lambda groups, count, recent: [
        (keywords[0], [{"id": index, "question": f"원래 질문 {index}", "key_points": ["즉시 로딩"]}])
        for index, keywords in enumerate(groups.values(), 1)])


def ask():
    return client.post("/interview/questions", json={
        "version_ids": [1], "posting_id": 1, "posting_version": 1, "count": 2})


FOUND = {"items": [
    found("JPA", "JPA", "JPA의 N+1 문제를 fetch join으로 해결했습니다.").model_dump(),
    found("Redis", "Redis", "Redis를 캐시로 써서 조회를 줄였습니다.").model_dump(),
]}


def generated(*texts, ids=(1, 2)):
    return {"items": [
        {"index": index, "reason": "이유", "question_id": id, "question": text}
        for index, (text, id) in enumerate(zip(texts, ids))]}


def checks(*items):
    """질문 확인에서 받는 세 답(기준과 맞는지, 정답을 알려 주는지 두 번). 항목마다 바꿀 값만 넣는다."""
    items = [{"matches": True, "grounded": True, "told": False, "explains": False, "closest": "", **item} for item in items]
    def leaks():
        return {"items": [
            {"index": index, "added": "", "explains": item["explains"],
             "points": [{"point": "즉시 로딩", "closest": item["closest"], "told": item["told"]}]}
            for index, item in enumerate(items)]}

    return (
        {"items": [{"index": index, "experience": "", "grounded": item["grounded"], "matches": item["matches"]}
                   for index, item in enumerate(items)]},
        leaks(),
        leaks(),
    )


def test_새로_만든_질문을_쓰고_답을_알려_주면_준비된_질문을_쓴다(monkeypatch):
    prepare_questions(monkeypatch)
    # 채점 기준이 그대로 적힌 두 번째 질문은 확인을 통과했다고 답해도 쓰지 않는다.
    reply(monkeypatch, FOUND, generated("JPA를 쓰셨는데 이유가 무엇인가요?", "즉시  로딩을 아시나요?"),
          *checks({}, {}))
    body = ask().json()
    assert body["questions"] == [
        {"question_id": 1, "text": "JPA를 쓰셨는데 이유가 무엇인가요?"}, {"question_id": 2, "text": "원래 질문 2"}]
    assert body["keywords"][0]["source"] == "PORTFOLIO"
    assert body["notice"] is None


@pytest.mark.parametrize("problem", [
    {"matches": False}, {"grounded": False}, {"told": True}, {"told": True, "closest": "새 질문"}, {"explains": True}])
def test_확인을_통과하지_못한_질문은_준비된_질문으로_바꾼다(monkeypatch, problem):
    prepare_questions(monkeypatch)
    reply(monkeypatch, FOUND, generated("새 질문 1", "새 질문 2"), *checks({}, problem))
    assert [q["text"] for q in ask().json()["questions"]] == ["새 질문 1", "원래 질문 2"]


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_확인_결과에서_빠진_질문은_쓰지_않는다(monkeypatch, missing):
    prepare_questions(monkeypatch)
    results = checks({}, {})
    results[missing]["items"].pop()
    reply(monkeypatch, FOUND, generated("새 질문 1", "새 질문 2"), *results)
    assert [q["text"] for q in ask().json()["questions"]] == ["새 질문 1", "원래 질문 2"]


@pytest.mark.parametrize("turn", [1, 2])
def test_채점_기준을_모두_확인하지_않은_질문은_쓰지_않는다(monkeypatch, turn):
    prepare_questions(monkeypatch)
    results = checks({}, {})
    results[turn]["items"][1]["points"] = []
    reply(monkeypatch, FOUND, generated("새 질문 1", "새 질문 2"), *results)
    assert [q["text"] for q in ask().json()["questions"]] == ["새 질문 1", "원래 질문 2"]


@pytest.mark.parametrize("turn", [1, 2])
def test_정답_노출을_한_번이라도_찾으면_쓰지_않는다(monkeypatch, turn):
    prepare_questions(monkeypatch)
    results = checks({}, {})
    results[turn]["items"][1]["points"][0]["told"] = True
    reply(monkeypatch, FOUND, generated("새 질문 1", "새 질문 2"), *results)
    assert [q["text"] for q in ask().json()["questions"]] == ["새 질문 1", "원래 질문 2"]


def test_통과하지_못한_질문만_한_번_더_만든다(monkeypatch):
    prepare_questions(monkeypatch)
    retried = checks({}, {})
    for result in retried:
        result["items"].pop(0)  # 이미 통과한 첫 번째 질문은 다시 묻지 않는다
    left = reply(monkeypatch, FOUND, generated("새 질문 1", "새 질문 2"), *checks({}, {"told": True}),
                 generated("다시 만든 질문", ids=(2,)), *retried)
    assert [q["text"] for q in ask().json()["questions"]] == ["새 질문 1", "다시 만든 질문"]
    assert not left


def test_떨어진_질문은_다시_만들지_못하면_확인을_또_받지_않는다(monkeypatch):
    prepare_questions(monkeypatch)
    left = reply(monkeypatch, FOUND, generated("새 질문 1", "새 질문 2"), *checks({}, {"told": True}),
                 GeminiError("만들기 실패"), *checks({}, {}))
    assert [q["text"] for q in ask().json()["questions"]] == ["새 질문 1", "원래 질문 2"]
    assert len(left) == 3


def test_확인만_실패하면_만든_질문을_두고_확인만_다시_한다(monkeypatch):
    prepare_questions(monkeypatch)
    left = reply(monkeypatch, FOUND, generated("새 질문 1", "새 질문 2"), *[GeminiError("확인 실패")] * 3,
                 *checks({}, {}))
    assert [q["text"] for q in ask().json()["questions"]] == ["새 질문 1", "새 질문 2"]
    assert not left


def test_다시_만들_때_이미_쓰는_질문은_고르지_않는다(monkeypatch):
    def question(id):
        return {"id": id, "question": f"원래 질문 {id}", "key_points": ["기준"]}

    keyword = found("JPA", "JPA", "JPA")
    reply(monkeypatch, generated("새 질문 A", "새 질문 B", ids=(9, 2)), *checks({}, {"matches": False}),
          generated("다시 만든 질문", ids=(9,)))
    picked = [(keyword, [question(1), question(9)]), (keyword, [question(2), question(9)])]
    result = asyncio.run(Service.write_questions(picked, time.monotonic() + 100))
    assert [(q.question_id, q.text) for q in result] == [(9, "새 질문 A"), (2, "원래 질문 2")]


def test_시간이_모자라면_다시_만들지_않는다(monkeypatch):
    prepare_questions(monkeypatch)
    clock = iter(range(0, 1000, 22))  # 시간을 볼 때마다 22초씩 지난 것으로 한다
    monkeypatch.setattr(Service, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    timeouts = []
    left = reply(monkeypatch, FOUND, generated("새 질문 1", "새 질문 2"), *checks({}, {"told": True}),
                 generated("다시 만든 질문", ids=(2,)))
    answer = Service.generate_parsed

    async def record(*args, timeout, **kwargs):
        timeouts.append(timeout)
        return await answer(*args, **kwargs)

    monkeypatch.setattr(Service, "generate_parsed", record)
    assert [q["text"] for q in ask().json()["questions"]] == ["새 질문 1", "원래 질문 2"]
    assert len(left) == 1
    # 질문 확인은 남은 시간(11초)까지만 기다린다.
    assert timeouts == [Service.EXTRACT_TIMEOUT, Service.GENERATE_TIMEOUT, 11, 11, 11]


def test_원래_질문에_있던_말은_정답_노출로_보지_않는다(monkeypatch):
    prepare_questions(monkeypatch)
    reply(monkeypatch, FOUND, generated("새 질문 1", "그렇다면 원래 질문 2"),
          *checks({}, {"told": True, "closest": "원래  질문 2"}))
    assert [q["text"] for q in ask().json()["questions"]] == ["새 질문 1", "그렇다면 원래 질문 2"]


@pytest.mark.parametrize("answers", [
    [GeminiError("만들기 실패")],
    [generated("새 질문 1"), GeminiError("확인 실패"), checks({})[1]],
    [generated("새 질문 1"), checks({})[0], GeminiError("확인 실패")],
    [generated("")],  # 쓸 수 있는 질문이 없으면 확인을 부르지 않는다
])
def test_질문을_만들거나_확인하지_못해도_준비된_질문으로_진행한다(monkeypatch, answers):
    prepare_questions(monkeypatch, {**SOURCES, "COVER_LETTER": ""})
    reply(monkeypatch, FOUND, *answers)
    body = ask().json()
    assert [q["text"] for q in body["questions"]] == ["원래 질문 1"]
    assert "자기소개서를 찾지 못해" in body["notice"]


@pytest.mark.parametrize(("sources", "answer", "status"), [
    ({"COVER_LETTER": "", "PORTFOLIO": ""}, None, 404),
    (SOURCES, {"items": []}, 409),
    (SOURCES, GeminiError("실패"), 502),
])
def test_질문을_만들_수_없으면_이유를_알린다(monkeypatch, sources, answer, status):
    prepare_questions(monkeypatch, sources)
    reply(monkeypatch, answer)
    response = ask()
    assert response.status_code == status
    assert response.json()["detail"]


# ---- 채점
def test_답변에_근거가_없는_판정은_낮춘다():
    points = Service.clean_points([
        judged(0, "MET", "쿼리가 한 번"), judged(1, "MET", "없는 말"), judged(2, "PARTIAL", ""),
        judged(3, "WRONG", "없는 말"), judged(4, "MET", "쿼리가 … 나갑니다."),
    ], 5, "조회 쿼리가  한 번 나가고 추가 쿼리가 나갑니다")
    assert [p.verdict for p in points] == ["MET", "PARTIAL", "MISSING", "MISSING", "MET"]
    assert points[1].quote is None and points[1].note is None


def test_맞는_다른_방법은_틀린_답으로_보지_않는다():
    points = [judged(0, "WRONG", "Sorted Set")]
    assert Service.clean_points(points, 1, "Sorted Set을 써요")[0].verdict == "WRONG"
    assert Service.clean_points(points, 1, "Sorted Set을 써요", valid_other=True)[0].verdict == "PARTIAL"


def test_빠진_기준이_있는_채점은_쓰지_않는다():
    with pytest.raises(GeminiError):
        Service.clean_points([judged(0, "MISSING")], 2, "답")


def test_꼬리_질문은_정답을_알려_주지_않는다():
    points = [GradedPoint(verdict="MET"), GradedPoint(verdict="MISSING")]
    keys = ["지연 로딩", "페치 조인"]
    assert Service.clean_follow_up("페치조인은요?", points, keys, "질문") == Service.DEFAULT_FOLLOW_UP
    assert Service.clean_follow_up("어떻게 줄이나요?", points, keys, "질문") == "어떻게 줄이나요?"
    assert Service.clean_follow_up("더 있나요?", points[:1], keys[:1], "질문") is None


@pytest.mark.parametrize("need_follow_up", [True, False])
def test_채점_API(monkeypatch, need_follow_up):
    reply(monkeypatch, {"review": "확인", "approach": "SAME", "points": [judged(0, "PARTIAL", "느려요").model_dump()], "follow_up": "왜 느린가요?"})
    response = client.post("/interview/grade", json={
        "question": "질문", "reference_answer": "답", "key_points": ["추가 조회"], "answer": "느려요",
        "need_follow_up": need_follow_up})
    assert response.json() == {
        "points": [{"verdict": "PARTIAL", "quote": "느려요", "note": "설명"}],
        "follow_up": "왜 느린가요?" if need_follow_up else None}


# ---- 피드백
def test_피드백은_문답_순서와_개수를_맞춘다(monkeypatch):
    turn = {"category": "JPA", "question": "질문", "reference_answer": "답", "answer": "답변",
            "points": [{"point": "기준", "verdict": "MISSING", "quote": None, "note": None}],
            "follow_up_question": None, "follow_up_answer": None}
    reply(monkeypatch, {"items": [{"index": 1, "feedback": "좋아요", "improved_answer": "예시"}], "overall": "총평"})
    response = client.post("/interview/feedback", json={"turns": [turn, turn]})
    assert response.json() == {"overall": "총평", "items": [
        {"feedback": None, "improved_answer": None}, {"feedback": "좋아요", "improved_answer": "예시"}]}
