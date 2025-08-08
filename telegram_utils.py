import telegram
import asyncio

def send_telegram(photo_path="alert.png", message="Phát hiện xâm nhập!"):
    try:
        my_token = "7957184082:AAE4PEmKIXwiqYJAzLzVzvE0UnJuGZ9yflY"
        bot = telegram.Bot(token=my_token)
        asyncio.run(bot.send_photo(chat_id="1672487338", photo=open(photo_path, "rb"), caption=message))
        print("Send success")
    except Exception as ex:
        print("Cannot send message to Telegram:", ex)
