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

TARGET_DATES = {
    "12월 27일": ["2026-12-27", "2026.12.27", "12-27", "12.27", "12/27", "12월 27일", "12월27일"],
    "12월 28일": ["2026-12-28", "2026.12.28", "12-28", "12.28", "12/28", "12월 28일", "12월28일"],
    "12월 29일": ["2026-12-29", "2026.12.29", "12-29", "12.29", "12/29", "12월 29일", "12월29일"],
}


def send_telegram(msg: str):
    if not TELEGRAM_TOKEN or not CHAT_ID:
        print("텔레그램 시크릿이 설정되지 않았습니다.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        resp = requests.post(url, json={"chat_id": CHAT_ID, "text": msg}, timeout=10)
        if resp.status_code != 200:
            print(f"텔레그램 응답 오류 ({resp.status_code}): {resp.text}")
    except Exception as e:
        print(f"텔레그램 전송 오류: {e}")


def find_select_frame(page):
    for frame in page.frames:
        try:
            if frame.locator("select").count() > 0:
                return frame
        except Exception:
            continue
    return None


def get_seoul_places(frame) -> list[tuple[str, str]]:
    """'서울'이 포함된 모든 시험장 (이름, value) 목록을 추출합니다."""
    places = []
    for sel in frame.locator("select").all():
        matched = []
        for opt in sel.locator("option").all():
            text = opt.inner_text().strip()
            val = opt.get_attribute("value")
            if val and "서울" in text:
                matched.append((text, val))
        if matched:
            places = matched
            break
    return places


def select_place(frame, target_name: str, target_val: str) -> bool:
    for sel in frame.locator("select").all():
        for opt in sel.locator("option").all():
            if opt.get_attribute("value") == target_val and opt.inner_text().strip() == target_name:
                sel.select_option(value=target_val)
                return True
    return False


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
                        return True

    for sel in selects:
        for opt in sel.locator("option").all():
            text = opt.inner_text().strip()
            if all(k in text for k in keywords):
                val = opt.get_attribute("value")
                if val:
                    sel.select_option(value=val)
                    return True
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

    img_btn = frame.locator(
        "a:visible:has(img[alt*='조회']), a:visible:has(img[alt*='검색']), input[type='image']:visible"
    )
    if img_btn.count() > 0:
        img_btn.first.click()
        return True

    return False


def check_once(send_status_report: bool = False):
    now = time.strftime("%H:%M:%S")
    print(f"[{now}] 서울 전체 시험장 (12/27~29) 조회 시작...")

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

        # 2. 서울 시험장 전체 목록 수집
        seoul_places = get_seoul_places(target_frame)
        print(f"감지된 서울 시험장 개수: {len(seoul_places)}곳")
        if not seoul_places:
            print("서울 시험장 옵션을 찾지 못했습니다.")
            if send_status_report:
                send_telegram("⚠️ [테스트 실패] 서울 시험장 옵션을 찾지 못했습니다.")
            browser.close()
            return

        all_target_rows = []
        available_slots = []
        seen_entries = set()

        # 3. 서울 시험장 하나씩 순회하며 조회
        for place_name, place_val in seoul_places:
            target_frame = find_select_frame(page)
            if not target_frame:
                continue

            if not select_place(target_frame, place_name, place_val):
                print(f"[{place_name}] 시험장 선택 실패")
                continue
            page.wait_for_timeout(400)

            select_by_keyword(target_frame, ["컴퓨터활용능력", "필기"])
            page.wait_for_timeout(400)

            select_by_keyword(target_frame, ["1급"], exact_first=["1급"])
            page.wait_for_timeout(400)

            if not click_search_button(target_frame):
                print(f"[{place_name}] 조회 버튼 클릭 실패")
                continue

            page.wait_for_timeout(1200)

            # 조회 후 갱신된 프레임에서 결과 테이블 검사
            target_frame = find_select_frame(page) or target_frame
            rows = target_frame.locator("table tr").all()
            found_here = False

            for row in rows:
                try:
                    text = " ".join(row.inner_text().split())
                except Exception:
                    continue

                for label, patterns in TARGET_DATES.items():
                    if any(pat in text for pat in patterns):
                        entry = f"[{label} | {place_name}] {text}"
                        if entry in seen_entries:
                            continue
                        seen_entries.add(entry)
                        found_here = True
                        all_target_rows.append(entry)
                        print(f"{label} 행 발견: {entry}")
                        if "마감" not in text and "없습니다" not in text:
                            available_slots.append(entry)

            if not found_here:
                print(f"[{place_name}] 27~29일 일정 없음/마감")

        # 4. 알림 전송 분기
        if available_slots:
            details = "\n".join(f"- {slot}" for slot in available_slots[:15])
            extra = f"\n...외 {len(available_slots) - 15}건" if len(available_slots) > 15 else ""
            msg = (
                f"🚨 [컴활 1급 필기 / 서울] 12/27~29 빈자리 발견!\n\n"
                f"{details}{extra}\n\n"
                f"👉 바로 접속: {HOME_URL}"
            )
            send_telegram(msg)
            print("빈자리 알림 전송 완료!")
        else:
            print("서울 전체 27~29일 빈자리 없음 (전부 마감 또는 미개설)")
            if send_status_report:
                summary = (
                    "\n".join(f"- {r}" for r in all_target_rows[:8])
                    if all_target_rows
                    else "- (표시된 27~29일 일정 없음 / 전체 마감)"
                )
                msg = (
                    f"✅ [모니터링 정상 작동 확인]\n"
                    f"서울 전체 시험장 {len(seoul_places)}곳 확인 완료 (대상: 12월 27일·28일·29일)\n"
                    f"현재 3일 모두 빈자리가 없습니다(마감 상태).\n\n"
                    f"조회된 내역:\n{summary}\n\n"
                    f"이후부터는 빈자리가 생길 때만 알림을 보내드립니다."
                )
                send_telegram(msg)
                print("수동 테스트 상태 보고 전송 완료!")

        browser.close()


def main():
    if IS_MANUAL_RUN:
        try:
            check_once(send_status_report=True)
        except Exception as e:
            print(f"실행 중 오류 발생: {e}")
            send_telegram(f"⚠️ [테스트 오류 발생]\n{e}")
        return

    # 6분 cron 안에서 조회 소요 시간을 감안해 약 3분 간격으로 2회 실행
    for i in range(2):
        start = time.time()
        try:
            check_once(send_status_report=False)
        except Exception as e:
            print(f"실행 중 오류 발생: {e}")
        if i == 0:
            elapsed = time.time() - start
            wait_sec = max(0, 180 - elapsed)
            if wait_sec > 0:
                time.sleep(wait_sec)


if __name__ == "__main__":
    main()
