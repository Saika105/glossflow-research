# Step 8.4 Handover: testing the GlossFlow app (v2 of this handover)

_v2 changes: only Jeem tests; 6 sentences instead of 14; a demo video of Jeem using the app is added._

**For:** Jeem
**From:** Saika
**Time needed:** about 45 minutes (15 min setup and learning the signs, 20 min recording, 10 min demo video)

## 1. What this is about
GlossFlow is our project's web app: you sign single ASL signs in front of your laptop camera, the app recognises
each sign, a language model fixes likely mistakes, and BART writes an English sentence and reads it aloud.
Everything runs inside your browser. **Nothing is uploaded anywhere.**

Your test is important because **you are a new person the model has never seen**. Your results become the
app's real-world accuracy in our report.

## 2. What Saika gives you
| File | What it is |
|---|---|
| `GlossFlow_App_v2.zip` | The app |
| `Step08_4_Handover_Jeem_v2.md` | This file |

## 3. What you need
- A laptop with a working **webcam** (built-in is fine), **Google Chrome**, and internet.
- **Python 3** (only to start the app on your laptop):
  - **Windows:** if you don't have it, install it from python.org. In the installer, **tick "Add python.exe to PATH"**.
  - **Mac:** Python 3 is usually there. If the Mac asks to install "command line developer tools", click Install.
- A room with **good light**, and a plain background if possible.

## 4. Before recording: learn the signs
Learn the signs in the table in section 7. Search "ASL sign for <word>" on YouTube, or look them up on
lifeprint.com or handspeak.com. Practise each one a few times.
Some words have more than one ASL version. If a sign keeps failing in the app, try another version.

## 5. Start the app (one time per session)
1. Unzip `GlossFlow_App_v2.zip`. You get a folder called `glossflow`.
2. Start it:
   - **Windows:** double-click `start_windows.bat`.
   - **Mac:** right-click `start_mac.command` → **Open** → **Open**.

   A black window opens. **Keep it open** the whole time. Your browser opens at `http://localhost:8000`.
3. Click **Load the models**. The first time downloads about 250 MB; wait until all 5 lines show ✓.
4. Scroll down and open **Testing**:
   - **Tester name or code:** type `jeem`.
   - **Tick "Keep every frame's hand/body points"**.
   - Read the **Self-check** line. It must say **5/5**. If it doesn't, stop and send Saika a screenshot.
5. **Do not change anything in Settings.**
6. Click **Start camera**. Sit so the camera sees you from the waist to above your head, both hands in view.
   You should see coloured dots on your hands and face.

## 6. How to sign one sentence (exactly this order)
1. Click in the box **"Sentence you are about to sign"** and type the sentence, e.g. `hello mom`.
2. Click on an empty part of the page (so the keys below don't type into the box).
3. For **each sign** in the sentence:
   1. Press **Space**. The video shows "● Recording sign".
   2. Make the sign.
   3. Put your hands down and press **Space** again. The sign appears under "Signs".
4. After the **last sign of the sentence**, press **Enter**. The English sentence appears and is spoken.

**Mistakes while signing**
- You made a sign wrong (you know you did) → press **Backspace** (removes the last sign) and sign it again.
- The whole sentence went wrong → press **Esc** and start that sentence again from step 1.
- **Do not** redo a sign just because the app read it wrongly. If you signed it correctly and the app is wrong,
  keep it. That is exactly what we are measuring.

Keep the app tab in front while recording. If you switch tabs, the browser slows the camera down.

## 7. What to record
### Round 1: 6 sentences, in this order
Type exactly the text in the "Type in the box" column.

| # | Signs, in order | Type in the box | Meaning |
|---|---|---|---|
| 1 | HELLO MOM | `hello mom` | Hello, Mom. |
| 2 | THANK-YOU DAD | `thank-you dad` | Thank you, Dad. |
| 3 | PLEASE WAIT | `please wait` | Please wait. |
| 4 | GIRL DRINK MILK | `girl drink milk` | The girl drinks milk. |
| 5 | CAT SLEEP BED | `cat sleep bed` | The cat sleeps on the bed. |
| 6 | MY DOG LIKE SNOW | `my dog like snow` | My dog likes snow. |

That is 16 different signs to learn: HELLO, MOM, THANK-YOU, DAD, PLEASE, WAIT, GIRL, DRINK, MILK, CAT, SLEEP, BED, MY, DOG, LIKE, SNOW.

When Round 1 is finished, click **Download test log** (this saves your work so far).

### Round 2: the same 6 sentences again
Same order, same way. Then click **Download test log** again.

### Round 3: 2 signs that are NOT in the app
The app only knows 250 signs and has no "I don't know" answer, so it will wrongly show one of its signs.
We want to record that. For **COMPUTER** and **TEACHER**:
1. Type `outside-list: computer` (then `outside-list: teacher`) in the box.
2. Space → sign it → Space → Enter.

Then click **Download test log** a last time.

### Demo video (for our presentation and report)
Record your screen while you use the app, so the video shows you signing and the sentence appearing.
1. Start the screen recording:
   - **Windows:** press **Windows + Alt + R** (Xbox Game Bar). Press it again to stop. The video is saved in `Videos\Captures`.
   - **Mac:** press **Command + Shift + 5**, choose "Record Entire Screen" (or the browser window), click Record. Stop with the ⏹ button in the menu bar. The video is saved on the Desktop.
2. Make sure **Sound: on** in the app, so the spoken sentence is in the video.
3. Sign 2 sentences from the table, e.g. `hello mom` and `girl drink milk`, the same way as above.
4. Stop the recording. About 1 minute is enough.
5. Rename the video to `glossflow_demo_jeem_v1.mp4` (or `.mov` on Mac).

Your face will be in this video. It is only for our presentation and report; tell Saika if you do **not** want it shown.

## 8. What you hand back to Saika
Put everything in one folder named `step08_4_jeem_v1`, zip it, and send it to Saika.

| File | Where to find it |
|---|---|
| **The last test log** (it contains all rounds) | Your Downloads folder: `glossflow_testlog_v2_jeem_<date>.json` (the newest one) |
| The earlier test logs | Downloads folder (same name, older times). Send them too, as a backup |
| A screenshot of the **Self-check: 5/5** line | Take it in step 5.4 |
| **The demo video** `glossflow_demo_jeem_v1.mp4` | Windows: `Videos\Captures`; Mac: Desktop |
| **README.md** (or README.txt) | You write it, see below |

**Your README must say:**
1. **What you did:** which rounds you finished, and anything you skipped or repeated.
2. **Your setup:** laptop model, Windows or Mac, browser, built-in or external webcam, room light (daylight / lamp / dim).
3. **Results you saw:** roughly how many signs looked right, which signs failed often.
4. **Problems:** anything that went wrong (errors, freezes, signs you weren't sure how to make).
5. **Where the files are:** list every file in your folder and what it is.

## 9. Privacy
- Your video is **never saved or uploaded**. The app only keeps the hand/body/lip **points** (numbers),
  and only in the log file you download yourself.
- The log has no picture of you. It is used only for this course project.
- The demo video is the only thing with your face, and only because you record it yourself for our presentation.

## 10. If something goes wrong
| Problem | What to do |
|---|---|
| Black window says Python is not found | Install Python 3 (section 3), then start again |
| Loading stops with a red error | Reload the page (F5). If it fails again, screenshot the red text and send it to Saika |
| Self-check is not 5/5 | Stop, screenshot it, send it to Saika |
| No dots on the hands | More light, move back from the camera, keep both hands in view |
| Space/Enter does nothing | Click on an empty part of the page first (not inside the text box) |
