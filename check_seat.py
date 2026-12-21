import os
import re
import time
import requests
from playwright.sync_api import sync_playwright

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")
IS_MANUAL_RUN = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"

HOME_URL = "https://license.korcham.net/"
TARGET_URL = "https://license.korcham.net/ex/dailyExamPlaceConf.do"
TARGET_DATE_PATTERNS = ["2026-12-27", "2026.12.27", "12-27", "12.27", "12/27"]


def send_telegram(msg: str):
    if not TELEGRAM_TOKEN or not CHAT_ID:
        print("텔레그램 시크릿이 설정되지 않았습니다.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": CHAT_ID, "text": msg}, timeout=10)
    except Exception as e:
        print(f"텔레그램 전송 오류: {e}")


def select_by_keyword(frame, keywords: list[str], exact_first: list[str] | None = None) -> bool:
    selects = frame.locator("select").all()

    if exact_first:
        for sel in selects:
            for opt in sel.locator("option").all():
                text = opt.inner_text().strip()
                if text in exact_first:
                    val = opt.get_attribute("value")
                    if val:
                        sel.select_option(value=val)
                        print(f"선택 완료(정확일치): {text} (value={val})")
                        return True

    for sel in selects:
        for opt in sel.locator("option").all():
            text = opt.inner_text().strip()
            if all(k in text for k in keywords):
                val = opt.get_attribute("value")
                if val:
                    sel.select_option(value=val)
                    print(f"선택 완료: {text} (value={val})")
                    return True

    print(f"선택 실패 (옵션 못 찾음): {keywords}")
    return False


def click_search_button(frame) -> bool:
    candidates = frame.locator("a:visible, button:visible").filter(
        has_text=re.compile(r"^\s*(조회|조회하기|검색)\s*$")
    )
    if candidates.count() > 0:
        candidates.first.click()
        return True

    input_btn = frame.locator(
        "input[type='button']:visible, input[type='submit']:visible"
    )
    for i in range(input_btn.count()):
        el = input_btn.nth(i)
        val = (el.get_attribute("value") or "").strip()
        if val in ("조회", "조회하기", "검색"):
            el.click()
            return True

    img_btn = frame.locator("a:visible:has(img[alt*='조회']), a:visible:has(img[alt*='검색']), input[type='image']:visible")
    if img_btn.count() > 0:
        img_btn.first.click()
        return True

    return False


def find_select_frame(page):
    for frame in page.frames:
        try:
            if frame.locator("select").count() > 0:
                return frame
        except Exception:
            continue
    return None


def check_once(send_status_report: bool = False):
    now = time.strftime("%H:%M:%S")
    print(f"[{now}] 조회 시작...")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            locale="ko-KR",
            viewport={"width": 1280, "height": 900},
        )
        page = context.new_page()

        # 1. 메인 페이지 접속 후 내부 프레임에서 시험장정보조회로 이동
        page.goto(HOME_URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(1500)

        content_frame = None
        for f in page.frames:
            if f != page.main_frame and f.url and f.url != "about:blank":
                content_frame = f
                break

        if content_frame:
            content_frame.goto(TARGET_URL, wait_until="domcontentloaded", timeout=60000)
        else:
            page.goto(TARGET_URL, wait_until="domcontentloaded", timeout=60000)

        page.wait_for_timeout(2000)

        target_frame = find_select_frame(page)
        if not target_frame:
            print("드롭다운 프레임을 찾지 못했습니다.")
            if send_status_report:
                send_telegram("⚠️ [테스트 실패] 시험장정보조회 페이지를 불러오지 못했습니다.")
            browser.close()
            return

        # 2. 지역(서울) -> 종목(컴활 필기) -> 등급(1급) 선택
        select_by_keyword(target_frame, ["서울"], exact_first=["서울", "서울특별시"])
        page.wait_for_timeout(1000)

        select_by_keyword(target_frame, ["컴퓨터활용능력", "필기"])
        page.wait_for_timeout(1000)

        select_by_keyword(target_frame, ["1급"], exact_first=["1급"])
        page.wait_for_timeout(1000)

        # 3. 실제 조회 버튼 클릭
        if click_search_button(target_frame):
            print("조회 버튼 클릭 완료")
            page.wait_for_timeout(3000)
        else:
            print("조회 버튼을 찾지 못했습니다.")
            if send_status_report:
                send_telegram("⚠️ [테스트 실패] 조회 버튼을 찾지 못했습니다.")
            browser.close()
            return

        # 4. 결과 테이블에서 27일 행 검사
        rows = target_frame.locator("table tr").all()
        all_27_rows = []
        available_slots = []

        for row in rows:
            text = " ".join(row.inner_text().split())
            if any(pat in text for pat in TARGET_DATE_PATTERNS):
                print(f"27일 행 발견: {text}")
                all_27_rows.append(text)
                if "마감" not in text and "없습니다" not in text:
                    available_slots.append(text)

        # 5. 알림 전송 분기
        if available_slots:
            details = "\n".join(f"- {slot}" for slot in available_slots)
            msg = f"🚨 [컴활 1급 필기 / 서울] 12월 27일 빈자리 발견!\n\n{details}\n\n👉 바로 접속: {HOME_URL}"
            send_telegram(msg)
            print("빈자리 알림 전송 완료!")
        else:
            print("27일 빈자리 없음 (전부 마감 또는 미개설)")
            if send_status_report:
                summary = "\n".join(f"- {r}" for r in all_27_rows[:5]) if all_27_rows else "- (표시된 27일 일정 없음 / 전체 마감)"
                msg = (
                    f"✅ [모니터링 정상 작동 확인]\n"
                    f"현재 12월 27일(컴활 1급 필기 / 서울)은 빈자리가 없습니다(마감 상태).\n\n"
                    f"조회된 내역:\n{summary}\n\n"
                    f"이후부터는 빈자리가 생길 때만 알림을 보내드립니다."
                )
                send_telegram(msg)
                print("수동 테스트 상태 보고 전송 완료!")

        browser.close()


def main():
    # 수동 실행(Run workflow) 시에는 1회만 조회 후 현재 상태를 텔레그램으로 보고하고 즉시 종료
    if IS_MANUAL_RUN:
        try:
            check_once(send_status_report=True)
        except Exception as e:
            print(f"실행 중 오류 발생: {e}")
            send_telegram(f"⚠️ [테스트 오류 발생]\n{e}")
        return

    # 자동 스케줄 실행 시에는 3분 간격으로 2회 조회 (빈자리 있을 때만 알림)
    for i in range(2):
        try:
            check_once(send_status_report=False)
        except Exception as e:
            print(f"실행 중 오류 발생: {e}")
        if i == 0:
            time.sleep(180)


if __name__ == "__main__":
    main()
