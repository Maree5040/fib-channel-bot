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
                    print(f"선택 완료: {text} (value={val})")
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
            viewport={"width": 1280, "height": 900},
        )
        page = context.new_page()

        # 1. 메인 페이지로 세션 확보 후 시험장정보조회로 직행
        page.goto(MAIN_URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(1000)
        page.goto(TARGET_URL, referer=MAIN_URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(2000)

        print(f"현재 URL: {page.url}")
        print(f"페이지 제목: {page.title()}")

        # 2. 드롭다운 확인
        selects = page.locator("select").all()
        print(f"감지된 드롭다운 개수: {len(selects)}")

        if len(selects) == 0:
            body_text = " ".join(page.locator("body").inner_text().split())[:400]
            print(f"[진단] 드롭다운 없음. 본문: {body_text}")
            browser.close()
            return

        # 3. 페이지 실제 순서대로 선택: 종목 -> 등급 -> 시도(서울)
        select_by_keyword(page, ["컴퓨터활용능력", "필기"])
        page.wait_for_timeout(1200)

        select_by_keyword(page, ["1급"])
        page.wait_for_timeout(1200)

        select_by_keyword(page, ["서울"])
        page.wait_for_timeout(1200)

        # 4. [조회하기] 버튼 클릭
        search_btn = page.locator("a, button, input[type='button'], input[type='submit']").filter(
            has_text=re.compile(r"조회")
        ).first
        if search_btn.count() > 0:
            search_btn.click()
            page.wait_for_timeout(3000)
            print("조회 버튼 클릭 완료")
        else:
            print("[진단] 조회 버튼을 찾지 못했습니다.")
            browser.close()
            return

        # 5. 결과 테이블에서 27일 행 검사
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
            msg = f"🚨 [컴활 1급 필기 / 서울] 12월 27일 빈자리 발견!\n\n{details}\n\n👉 바로 접속: {TARGET_URL}"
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
