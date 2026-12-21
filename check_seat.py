import os
import re
import time
import requests
from playwright.sync_api import sync_playwright

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

HOME_URL = "https://license.korcham.net/"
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
            viewport={"width": 1280, "height": 900},
        )
        page = context.new_page()

        # 1. 홈페이지 접속
        page.goto(HOME_URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(2000)

        # 2. [개별접수] 클릭 (새 탭으로 열릴 경우 대비)
        indiv_btn = page.get_by_text(re.compile(r"개별\s*접수")).first
        if indiv_btn.count() > 0:
            with context.expect_page(timeout=5000) as new_page_info:
                try:
                    indiv_btn.click()
                except Exception:
                    pass
            try:
                page = new_page_info.value
                page.wait_for_load_state("domcontentloaded")
            except Exception:
                pass
            page.wait_for_timeout(2000)
            print(f"개별접수 이동 완료: {page.url}")

        # 3. [접수안내] 마우스 올리기/클릭 -> [시험장정보조회] 클릭
        info_menu = page.get_by_text(re.compile(r"접수\s*안내")).first
        if info_menu.count() > 0:
            info_menu.hover()
            page.wait_for_timeout(800)
            try:
                info_menu.click()
                page.wait_for_timeout(800)
            except Exception:
                pass

        place_menu = page.get_by_text(re.compile(r"시험장\s*정보\s*조회")).first
        place_menu.click(timeout=15000)
        page.wait_for_timeout(2500)
        print(f"시험장정보조회 이동 완료: {page.url}")

        # 4. iframe 확인 및 드롭다운 탐색
        target_frame = page.main_frame
        for frame in page.frames:
            if frame.locator("select").count() > 0:
                target_frame = frame
                break

        select_count = target_frame.locator("select").count()
        print(f"감지된 드롭다운 개수: {select_count}")

        if select_count == 0:
            body_text = " ".join(page.locator("body").inner_text().split())[:300]
            print(f"[진단] 페이지 본문 일부: {body_text}")
            browser.close()
            return

        # 5. 지역, 종목, 등급 선택
        select_by_keyword(target_frame, ["서울"])
        page.wait_for_timeout(1000)

        select_by_keyword(target_frame, ["컴퓨터활용능력", "필기"])
        page.wait_for_timeout(1000)

        select_by_keyword(target_frame, ["1급"])
        page.wait_for_timeout(1000)

        # 6. [조회] 버튼 클릭
        search_btn = target_frame.locator("button, a, input[type='button'], input[type='submit']").filter(
            has_text=re.compile("조회")
        ).first
        search_btn.click()
        page.wait_for_timeout(3000)

        # 7. 결과 테이블에서 27일 행 검사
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
            msg = f"🚨 [컴활 1급 필기 / 서울] 12월 27일 빈자리 발견!\n\n{details}\n\n👉 바로 접속: {page.url}"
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
