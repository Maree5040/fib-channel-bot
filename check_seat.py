import os
import re
import time
import requests
from playwright.sync_api import sync_playwright

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

MAIN_URL = "https://license.korcham.net/indexmain.jsp"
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


def select_by_keyword(frame, keywords: list[str]) -> bool:
    selects = frame.locator("select").all()
    for sel in selects:
        options = sel.locator("option").all()
        for opt in options:
            text = opt.inner_text().strip()
            if all(k in text for k in keywords):
                val = opt.get_attribute("value")
                if val:
                    sel.select_option(value=val)
                    print(f"선택 완료: {text}")
                    return True
    print(f"선택 실패 (옵션 못 찾음): {keywords}")
    return False


def check_once():
    now = time.strftime("%H:%M:%S")
    print(f"[{now}] 조회 시작...")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            locale="ko-KR",
        )
        page = context.new_page()

        # 1. 메인 페이지 먼저 방문 (세션/쿠키 확보) 후 시험장정보조회 이동
        page.goto(MAIN_URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(1500)
        page.goto(TARGET_URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(2500)

        print(f"현재 URL: {page.url}")
        print(f"페이지 제목: {page.title()}")

        # 2. iframe이 있는지 확인하고 select가 들어있는 프레임 찾기
        target_frame = page.main_frame
        for frame in page.frames:
            if frame.locator("select").count() > 0:
                target_frame = frame
                break

        select_count = target_frame.locator("select").count()
        print(f"감지된 드롭다운(select) 개수: {select_count}")

        # 디버깅용: 드롭다운이 0개면 페이지 앞부분 텍스트 출력
        if select_count == 0:
            body_text = " ".join(page.locator("body").inner_text().split())[:300]
            print(f"[진단] 페이지 본문 일부: {body_text}")
            browser.close()
            return

        # 3. 지역, 종목, 등급 순차 선택
        select_by_keyword(target_frame, ["서울"])
        page.wait_for_timeout(1000)

        select_by_keyword(target_frame, ["컴퓨터활용능력", "필기"])
        page.wait_for_timeout(1000)

        select_by_keyword(target_frame, ["1급"])
        page.wait_for_timeout(1000)

        # 4. [조회하기] 버튼 클릭
        search_btn = target_frame.locator("button, a, input[type='button'], input[type='submit']").filter(
            has_text=re.compile("조회")
        ).first
        search_btn.click()
        page.wait_for_timeout(3000)

        # 5. 결과 테이블에서 27일 행 검사
        rows = target_frame.locator("table tr").all()
        available_slots = []

        for row in rows:
            text = " ".join(row.inner_text().split())
            if any(pat in text for pat in TARGET_DATE_PATTERNS):
                print(f"27일 행 발견: {text}")
                if "마감" not in text and "없습니다" not in text:
                    available_slots.append(text)

        if available_slots:
            details = "\n".join(f"- {slot}" for slot in available_slots)
            msg = f"🚨 [컴활 1급 필기 / 서울] 12월 27일 빈자리 발견!\n\n{details}\n\n👉 바로 접속: {TARGET_URL}"
            send_telegram(msg)
            print("알림 전송 완료!")
        else:
            print("27일 빈자리 없음 (전부 마감 또는 미개설)")

        browser.close()


def main():
    for i in range(2):
        try:
            check_once()
        except Exception as e:
            print(f"실행 중 오류 발생: {e}")
        if i == 0:
            time.sleep(180)


if __name__ == "__main__":
    main()
