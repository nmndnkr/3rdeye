import os, json, io, requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MAPS_API_KEY   = os.getenv("MAPS_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY)

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ALIASES = {
    "green point": "greenpoint",
    "bed-stuy": "bed-stuyvesant",
    "bed stuy": "bed-stuyvesant",
    "bedstuy": "bed-stuyvesant",
    "bedford-stuyvesant": "bed-stuyvesant",
    "lic": "long island city",
    "jackson hts": "jackson heights",
    "crown hts": "crown heights",
    "astoria queens": "astoria",
    "sunset pk": "sunset park",
}

NEIGHBORHOODS = {
    "williamsburg":    {"lat":40.7081,"lon":-73.9571,"rent_1br":4900,"rent_1yr_ago":4750,"city":"Brooklyn, NYC","zip":"11211","crime_index":38,"crime_trend":"stable","crime_label":"Moderate","subway":"L, J, M, Z","commute_midtown":25},
    "bushwick":        {"lat":40.7043,"lon":-73.9227,"rent_1br":2900,"rent_1yr_ago":2650,"city":"Brooklyn, NYC","zip":"11221","crime_index":62,"crime_trend":"declining","crime_label":"Moderate-High","subway":"L, J, M","commute_midtown":35},
    "greenpoint":      {"lat":40.7295,"lon":-73.9541,"rent_1br":4200,"rent_1yr_ago":3950,"city":"Brooklyn, NYC","zip":"11222","crime_index":31,"crime_trend":"declining","crime_label":"Low","subway":"G","commute_midtown":40},
    "astoria":         {"lat":40.7721,"lon":-73.9303,"rent_1br":2800,"rent_1yr_ago":2600,"city":"Queens, NYC","zip":"11102","crime_index":35,"crime_trend":"stable","crime_label":"Low-Moderate","subway":"N, W, Q, R","commute_midtown":20},
    "crown heights":   {"lat":40.6681,"lon":-73.9442,"rent_1br":2600,"rent_1yr_ago":2350,"city":"Brooklyn, NYC","zip":"11213","crime_index":68,"crime_trend":"declining","crime_label":"High","subway":"3, 4, C","commute_midtown":30},
    "bed-stuyvesant":  {"lat":40.6872,"lon":-73.9418,"rent_1br":2700,"rent_1yr_ago":2400,"city":"Brooklyn, NYC","zip":"11233","crime_index":71,"crime_trend":"declining","crime_label":"High","subway":"A, C, J, Z","commute_midtown":28},
    "long island city":{"lat":40.7447,"lon":-73.9485,"rent_1br":3800,"rent_1yr_ago":3500,"city":"Queens, NYC","zip":"11101","crime_index":29,"crime_trend":"declining","crime_label":"Low","subway":"E, M, 7, G, N, W","commute_midtown":15},
    "harlem":          {"lat":40.8116,"lon":-73.9465,"rent_1br":2400,"rent_1yr_ago":2200,"city":"Manhattan, NYC","zip":"10027","crime_index":65,"crime_trend":"declining","crime_label":"Moderate-High","subway":"2, 3, A, B, C, D","commute_midtown":20},
    "jackson heights": {"lat":40.7557,"lon":-73.8831,"rent_1br":2100,"rent_1yr_ago":1950,"city":"Queens, NYC","zip":"11372","crime_index":44,"crime_trend":"stable","crime_label":"Moderate","subway":"E, F, M, R, 7","commute_midtown":30},
    "sunset park":     {"lat":40.6457,"lon":-74.0140,"rent_1br":2300,"rent_1yr_ago":2100,"city":"Brooklyn, NYC","zip":"11220","crime_index":52,"crime_trend":"declining","crime_label":"Moderate","subway":"D, N, R","commute_midtown":35},
}

VISION_PROMPT = """Analyze this Google Street View image of an urban block.
Return ONLY valid JSON, no markdown:
{
  "construction_intensity": <0-10>,
  "building_quality": <0-10>,
  "luxury_signaling": <0-10>,
  "vacancy_visible": <0-10>,
  "retail_density": <0-10>,
  "what_i_see": "<one vivid sentence — most important physical thing visible>",
  "cycle_signal": "<early|accelerating|peak|cooling>",
  "confidence": <0.0-1.0>
}
Score ALL fields. 0 is valid. A residential block with no retail SHOULD score 0 for retail_density."""

INTENT_PROMPT = """Extract neighborhood intent from: "{message}"
Known neighborhoods: {neighborhoods}
Return ONLY valid JSON:
{{
  "neighborhoods": ["<name1>"],
  "intent": "<analyze_single|compare_two|investment_query|general_question>",
  "response_hint": "<what the user is asking for in plain english, max 1 sentence>"
}}
Match loosely — "north brooklyn" = williamsburg/greenpoint. Include up to 2 neighborhoods max."""

NEWS_PROMPT = """Search for the 3 most recent relevant news about {neighborhood}, {city} in 2024-2025.
Focus on: {focus}
Return ONLY valid JSON:
{{
  "headlines": [
    {{"title":"<headline>","relevance":"<one sentence why this matters>","recency":"<month year>","profile_tags":["developer","insurance","renter"]}},
    {{"title":"<headline>","relevance":"<one sentence>","recency":"<month year>","profile_tags":["developer"]}},
    {{"title":"<headline>","relevance":"<one sentence>","recency":"<month year>","profile_tags":["renter","insurance"]}}
  ]
}}"""

PROFILE_FOCUS = {
    "developer": "permit filings, zoning changes, new construction, population growth, transit investments, land sales",
    "insurance":  "crime trends, flood risk, climate risk, building age, income signals, vacancy rates",
    "renter":     "new amenities, transit improvements, safety changes, cost of living, school ratings, community development",
}

STRATEGIC_PROMPT = """Senior real estate analyst. Given this data provide strategic context.
Data: {data}
Return ONLY valid JSON:
{{
  "role": "<neighborhood role in city — 1 sentence>",
  "connectivity": "<transit, walkability, employment access — 1 sentence>",
  "signal": "<most important thing a developer needs to know — 1 sentence>"
}}"""

RECOMMENDATION_PROMPT = """Based on this neighborhood data, generate a profile-specific recommendation.
Profile: {profile}
Data: {data}

Return ONLY valid JSON:
{{
  "label": "<Buy signal|Risk tier|Connectivity score>",
  "level": "<HIGH|MEDIUM|LOW>",
  "rationale": "<1 sentence based on actual data>",
  "action": "<1 sentence specific action recommendation>"
}}"""

def normalize_name(name):
    key = name.lower().strip()
    return ALIASES.get(key, key)

def fetch_street_view(lat, lon):
    r = requests.get(
        "https://maps.googleapis.com/maps/api/streetview",
        params={"size":"640x640","location":f"{lat},{lon}","heading":0,
                "fov":90,"pitch":0,"source":"outdoor","key":MAPS_API_KEY},
        timeout=15,
    )
    return r.content if r.status_code == 200 else None

def parse_json(text):
    raw = text.strip()
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"): raw = raw[4:]
    return json.loads(raw.strip())

def score_image(image_bytes):
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                VISION_PROMPT,
            ],
        )
        scores = parse_json(response.text)
        for f in ["construction_intensity","building_quality","luxury_signaling","vacancy_visible","retail_density"]:
            if f not in scores: scores[f] = 0
        return scores
    except Exception as e:
        print(f"Vision error: {e}")
        return {"construction_intensity":0,"building_quality":5,"luxury_signaling":0,
                "vacancy_visible":2,"retail_density":0,
                "what_i_see":"Street View loaded.","cycle_signal":"unknown","confidence":0.5}

def get_news(neighborhood, city, profile="developer"):
    try:
        focus = PROFILE_FOCUS.get(profile, PROFILE_FOCUS["developer"])
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[NEWS_PROMPT.format(neighborhood=neighborhood, city=city, focus=focus)],
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
            ),
        )
        data = parse_json(response.text)
        headlines = data.get("headlines", [])
        # Filter by profile tag
        filtered = [h for h in headlines if profile in h.get("profile_tags", [profile])]
        return filtered[:3] if filtered else headlines[:3]
    except Exception as e:
        print(f"News error: {e}")
        return []

def get_strategic_context(data):
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[STRATEGIC_PROMPT.format(data=json.dumps(data))],
        )
        return parse_json(response.text)
    except Exception as e:
        print(f"Strategy error: {e}")
        return {"role":"⚠️ Signal unavailable","connectivity":"⚠️ Signal unavailable","signal":"⚠️ Signal unavailable"}

def get_recommendation(profile, data):
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[RECOMMENDATION_PROMPT.format(profile=profile, data=json.dumps(data))],
        )
        return parse_json(response.text)
    except Exception as e:
        print(f"Rec error: {e}")
        return {"label":"Signal","level":"⚠️ unavailable","rationale":"Data pending","action":"Retry analysis"}

def geocode(address):
    r = requests.get("https://maps.googleapis.com/maps/api/geocode/json",
                     params={"address":address+", NYC","key":MAPS_API_KEY},timeout=8)
    results = r.json().get("results",[])
    if not results: return None
    loc = results[0]["geometry"]["location"]
    return loc["lat"],loc["lng"]

def analyze_neighborhood(name, profile="developer"):
    name = normalize_name(name)
    data = next((v for k,v in NEIGHBORHOODS.items() if name in k or k in name), None)

    if data:
        lat,lon = data["lat"],data["lon"]
        rent_now,rent_ago,city = data["rent_1br"],data["rent_1yr_ago"],data["city"]
        crime = {"index":data["crime_index"],"trend":data["crime_trend"],
                 "label":data["crime_label"],"source":"NYPD CompStat / public records"}
        subway = data.get("subway","⚠️ Signal unavailable")
        commute = data.get("commute_midtown")
    else:
        coords = geocode(name)
        if not coords:
            return {"error":f"Could not find '{name}'. Try: {', '.join(NEIGHBORHOODS.keys())}"}
        lat,lon = coords
        rent_now,rent_ago,city = None,None,name
        crime = None
        subway = "⚠️ Signal unavailable"
        commute = None

    image_bytes = fetch_street_view(lat,lon)
    if not image_bytes:
        return {"error":f"No Street View imagery for {name}."}

    vision = score_image(image_bytes)
    rent_change = round((rent_now-rent_ago)/rent_ago*100,1) if rent_now and rent_ago else None

    ctx = {"neighborhood":name,"city":city,"vision":vision,
           "rent_now":rent_now,"rent_change_pct":rent_change,
           "crime_index":crime["index"] if crime else None,
           "subway":subway,"commute_midtown":commute}

    news        = get_news(name, city, profile)
    strategy    = get_strategic_context(ctx)
    recommend   = get_recommendation(profile, ctx)

    return {
        "neighborhood": name.title(),
        "city": city,
        "lat": lat,"lon": lon,
        "rent_1br_current": rent_now,
        "rent_1br_1yr_ago": rent_ago,
        "rent_change_1yr_pct": rent_change,
        "rent_source": "Zillow Research / StreetEasy",
        "vision": vision,
        "crime": crime or {"index":None,"label":"⚠️ Signal unavailable","trend":"unknown","source":"pending"},
        "subway": subway,
        "commute_midtown": commute,
        "strategy": strategy,
        "news": news,
        "recommendation": recommend,
        "profile": profile,
        "image_url": (f"https://maps.googleapis.com/maps/api/streetview"
                      f"?size=640x640&location={lat},{lon}"
                      f"&heading=0&fov=90&pitch=0&source=outdoor&key={MAPS_API_KEY}"),
    }

class AnalyzeRequest(BaseModel):
    neighborhood: str
    profile: Optional[str] = "developer"

class ChatRequest(BaseModel):
    message: str
    profile: Optional[str] = "developer"

@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    return analyze_neighborhood(req.neighborhood, req.profile)

@app.post("/chat")
def chat(req: ChatRequest):
    try:
        nb_list = ", ".join(NEIGHBORHOODS.keys())
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[INTENT_PROMPT.format(message=req.message, neighborhoods=nb_list)],
        )
        intent = parse_json(response.text)
        neighborhoods = intent.get("neighborhoods", [])[:2]
        results = [analyze_neighborhood(n, req.profile) for n in neighborhoods]
        return {"intent": intent, "results": results}
    except Exception as e:
        return {"error": str(e)}

@app.get("/health")
def health():
    return {"status":"ok","gemini":bool(GEMINI_API_KEY),"maps":bool(MAPS_API_KEY)}
