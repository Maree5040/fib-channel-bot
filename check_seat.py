import os
import re
import time
import requests
from playwright.sync_api import sync_playwright

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

URL = "https://license.korcham.net/ex/dailyExamPlaceConf.do"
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


def select_by_keyword(page, keywords: list[str]) -> bool:
    """페이지 내 모든 <select>에서 특정 키워드가 모두 포함된 옵션을 찾아 선택합니다."""
    selects = page.locator("select").all()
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

        # 1. 페이지 접속 (로딩 조건 완화 + 타임아웃 60초)
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(3000)
        print(f"접속 성공 - 페이지 제목: {page.title()}")

        # 2. 지역, 종목, 등급 순차 선택
        select_by_keyword(page, ["서울"])
        page.wait_for_timeout(1500)

        select_by_keyword(page, ["컴퓨터활용능력", "필기"])
        page.wait_for_timeout(1500)

        select_by_keyword(page, ["1급"])
        page.wait_for_timeout(1500)

        # 3. [조회] 버튼 클릭
        search_btn = page.locator("button, a, input[type='button'], input[type='submit']").filter(
            has_text=re.compile("조회")
        ).first
        search_btn.click()
        page.wait_for_timeout(3000)

        # 4. 결과 테이블에서 27일 행 검사
        rows = page.locator("table tr").all()
        available_slots = []

        for row in rows:
            text = " ".join(row.inner_text().split())
            if any(pat in text for pat in TARGET_DATE_PATTERNS):
                print(f"27일 행 발견: {text}")
                if "마감" not in text and "없습니다" not in text:
                    available_slots.append(text)

        if available_slots:
            details = "\n".join(f"- {slot}" for slot in available_slots)
            msg = f"🚨 [컴활 1급 필기 / 서울] 12월 27일 빈자리 발견!\n\n{details}\n\n👉 바로 접속: {URL}"
            send_telegram(msg)
            print("알림 전송 완료!")
        else:
            print("27일 빈자리 없음 (전부 마감 또는 미개설)")

        browser.close()


def main():
    # 6분 cron 안에서 0분, 3분 시점에 총 2회 실행 -> 3분 간격 효과
    for i in range(2):
        try:
            check_once()
        except Exception as e:
            print(f"실행 중 오류 발생: {e}")
        if i == 0:
            time.sleep(180)


if __name__ == "__main__":
    main()
