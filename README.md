# تحلیل Advertising

## هدف پروژه
این پروژه یک pipeline ساده برای تحلیل مجموعه‌داده `Advertising.csv` است که در آن ممیزی داده، EDA، مدل‌های baseline رگرسیون خطی، تشخیص residual و مقایسه `OLS` / `Ridge` / `Lasso` انجام می‌شود. خروجی‌های عددی در terminal چاپ می‌شوند و چند نمودار `PNG` کنار فایل داده ذخیره می‌شوند.

## ساختار فایل‌ها
- `advertising_analysis.py`: اسکریپت اصلی تحلیل
- `Advertising.csv`: ورودی داده
- `advertising_eda.png`: خروجی EDA
- `residuals_vs_fitted.png`: نمودار residuals در برابر fitted values
- `qq_plot.png`: Q-Q plot
- `scale_location.png`: نمودار Scale-Location
- `residuals_vs_leverage.png`: نمودار leverage در برابر studentized residual
- `README.md`: توضیحات پروژه
- `.gitignore`: الگوهای ignore برای فایل‌های موقت و خروجی‌ها

## پیش‌نیازهای نصب
اسکریپت با Python و کتابخانه‌های زیر اجرا می‌شود:

```bash
pip install pandas numpy matplotlib scipy statsmodels scikit-learn
```

## روش اجرا
### اجرا از مسیر `/mnt/data`
چون اسکریپت داده را نسبت به مسیر خودش می‌خواند، کافی است فایل‌ها در `/mnt/data` باشند:

```bash
cd /mnt/data
python advertising_analysis.py
```

### اجرای عمومی
اگر فایل‌ها را در پوشه دیگری نگه داشته‌اید، کافی است `Advertising.csv` در همان پوشه‌ای باشد که `advertising_analysis.py` قرار دارد و سپس اسکریپت را اجرا کنید:

```bash
python /path/to/advertising_analysis.py
```

## مراحل تحلیل
### 1) Data audit
اسکریپت ابتدا:
- `shape` داده را چاپ می‌کند
- نام ستون‌ها را نشان می‌دهد
- تعداد `missing values` و `duplicate rows` را گزارش می‌کند

### 2) EDA
روی داده‌ی عددی موارد زیر انجام می‌شود:
- `histogram`
- `boxplot`
- `correlation matrix`
- `descriptive statistics`

خروجی EDA در فایل `advertising_eda.png` ذخیره می‌شود.

### 3) Baseline models
سه مدل `LinearRegression` آموزش داده می‌شوند:
- Model 1: فقط `TV`
- Model 2: `TV` و `radio`
- Model 3: `TV`، `radio` و `newspaper`

برای هر مدل این موارد چاپ می‌شود:
- `intercept`
- `coefficients`
- `MAE`
- `RMSE`
- `R2`
- `5-fold CV` روی بخش train

### 4) Diagnostics
تشخیص‌ها فقط روی `Model 2` با ویژگی‌های `TV` و `radio` انجام می‌شود:
- summary residuals روی train و test
- `Breusch-Pagan test`
- `Shapiro-Wilk test`
- `Pearson correlation` بین fitted values و residuals
- 5 مشاهده با بیشترین `Cook's distance`

نمودارهای diagnostics هم ذخیره می‌شوند:
- `residuals_vs_fitted.png`
- `qq_plot.png`
- `scale_location.png`
- `residuals_vs_leverage.png`

### 5) OLS / Ridge / Lasso
در بخش مقایسه نهایی، مدل‌های زیر روی `TV` و `radio` مقایسه می‌شوند:
- `OLS`
- `Ridge`
- `Lasso`

برای `Ridge` و `Lasso` از `StandardScaler` و `GridSearchCV` با grid از `alpha` روی بازه `10^-4` تا `10^4` استفاده می‌شود. خروجی این بخش شامل test metrics، `CV RMSE`، `alpha` بهینه و ضرایب برگردانده‌شده به مقیاس اصلی است.

## فایل‌های PNG خروجی
این اسکریپت چهار فایل diagnostic و یک فایل EDA تولید می‌کند:
- `advertising_eda.png`
- `residuals_vs_fitted.png`
- `qq_plot.png`
- `scale_location.png`
- `residuals_vs_leverage.png`

همه فایل‌ها در همان دایرکتوری `advertising_analysis.py` ذخیره می‌شوند.

## نکات مربوط به ورودی `Advertising.csv`
- ستون‌های الزامی: `TV`، `radio`، `newspaper` و `sales`
- ستون `Unnamed: 0` اگر وجود داشته باشد، برای گزارش‌گیری استفاده می‌شود اما برای مدل‌سازی حذف می‌شود
- داده باید عددی و قابل خواندن با `pandas.read_csv` باشد
- اگر یکی از ستون‌های الزامی موجود نباشد، اسکریپت با `ValueError` متوقف می‌شود

## تفسیر کوتاه نتایج مورد انتظار
بر اساس منطق اسکریپت، معمولاً `Model 2` یعنی ترکیب `TV` و `radio` به‌عنوان baseline بهتر از مدل تک‌متغیره و اغلب هم‌سطح یا بهتر از مدل سه‌متغیره دیده می‌شود. بخش regularization هم معمولاً بهبود چشمگیری نسبت به `OLS` ایجاد نمی‌کند، چون featureها کم و مسئله ساده است. در diagnostics هم باید برای نرمال‌بودن residualها، همسانی واریانس، و وجود observationهای اثرگذار دقت کرد.

## محدودیت‌ها
- اسکریپت فقط linear models را بررسی می‌کند و سراغ non-linear modelها نمی‌رود
- split آموزش/آزمون یک‌بار و با `random_state=42` انجام می‌شود
- diagnostics فقط برای `Model 2` اجرا می‌شود
- regularization فقط روی `TV` و `radio` مقایسه می‌شود، نه روی همه featureها
- هیچ save از مدل نهایی یا artifacts جدی‌تر از PNGها انجام نمی‌شود

## مجوز و یادداشت استفاده
در فایل‌های موجود مجوز صریحی تعریف نشده است. این README فقط برای مستندسازی و استفاده محلی از همین اسکریپت نوشته شده است. برای استفاده مجدد یا انتشار، وضعیت license پروژه و منبع داده را جداگانه بررسی کنید.
