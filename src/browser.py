import time
import cv2
import numpy as np
from io import BytesIO
from PIL import Image

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from webdriver_manager.chrome import ChromeDriverManager


def start_driver():
    options = Options()
    options.add_argument("--start-maximized")
    options.add_experimental_option("prefs", {
        "profile.default_content_setting_values.notifications": 2
    })
    service = Service(ChromeDriverManager().install())
    return webdriver.Chrome(service=service, options=options)


def screenshot_to_cv2(driver):
    # capture le screenshot et convert en image OpenCV
    png = driver.get_screenshot_as_png()
    img = Image.open(BytesIO(png)).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def accept_cookies(driver):
    selectors = [
        (By.XPATH, "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'accept')]"),
        (By.XPATH, "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'agree')]"),
        (By.XPATH, "//button[contains(translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'accepter')]"),
        (By.ID, "onetrust-accept-btn-handler"),
    ]
    for by, value in selectors:
        try:
            btn = WebDriverWait(driver, 4).until(EC.element_to_be_clickable((by, value)))
            btn.click()
            time.sleep(0.8)
            return
        except (TimeoutException, NoSuchElementException):
            continue


def new_grid(driver):
    # Clique sur 'New Game' ou recharge la page pour obtenir un nouveau puzzle.
    try:
        btn = WebDriverWait(driver, 5).until(
            EC.element_to_be_clickable((By.XPATH,
                "//*[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'new game')]"
            ))
        )
        btn.click()
        time.sleep(2.5)
        for sel in ["//button[contains(text(),'Yes')]", "//button[contains(text(),'OK')]",
                    "//button[contains(text(),'Oui')]"]:
            try:
                driver.find_element(By.XPATH, sel).click()
                time.sleep(1.5)
                break
            except NoSuchElementException:
                continue
    except (TimeoutException, NoSuchElementException):
        driver.refresh()
        time.sleep(3)
