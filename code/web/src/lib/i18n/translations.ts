// Từ điển song ngữ (vi/en) cho toàn bộ chuỗi hiển thị trong lớp web - khoá tổ chức theo đúng tên
// component để dễ đối chiếu khi sửa. Giá trị có thể là chuỗi tĩnh hoặc hàm (khi cần chèn số/biến).
// KHÔNG đụng tới hợp đồng JSON backend (trường dữ liệu như "san"/"nganh"/"cau_hinh" vẫn nguyên văn
// tiếng Việt) - chỉ đổi NHÃN hiển thị, giống cách `NHAN_CAU_HINH`/`NHAN_KHUNG_THOI_GIAN` đã làm.
export type NgonNgu = "vi" | "en";

// Tên công ty là tên PHÁP NHÂN thật (dữ liệu, không phải chữ UI) - hệ thống không có tên tiếng Anh
// chính thức cho 707 công ty nên KHÔNG dịch toàn bộ bằng AI (rủi ro dịch sai/bịa tên riêng). Chỉ
// dịch CƠ GIỚI phần tiền tố loại hình doanh nghiệp (CTCP/Ngân hàng TMCP/Tổng Công ty/Tập đoàn) sang
// hậu tố tiếng Anh tương ứng, đặt ở CUỐI tên theo đúng thứ tự văn phạm tiếng Anh (vd "CTCP Nhựa An
// Phát Xanh" → "Nhựa An Phát Xanh JSC") - phần tên riêng/mô tả bên trong (vd "Nhựa") vẫn giữ nguyên
// tiếng Việt, không bịa đặt bản dịch. Áp phủ 706/707 mã hiện có (kiểm qua dữ liệu thật).
const TIEN_TO_PHAP_LY: { re: RegExp; hauTo: string }[] = [
  { re: /^CTCP\s+/i, hauTo: "JSC" },
  { re: /^Ngân hàng TMCP\s+/i, hauTo: "Joint Stock Commercial Bank" },
  { re: /^Tổng [Cc]ông ty(?: [Cc]ổ phần)?\s+/i, hauTo: "Corporation" },
  { re: /^Tập đoàn\s+/i, hauTo: "Group" },
];

export function dichTenCongTy(ten: string, ngonNgu: NgonNgu): string {
  if (ngonNgu !== "en") return ten;
  for (const { re, hauTo } of TIEN_TO_PHAP_LY) {
    if (re.test(ten)) {
      const phanConLai = ten.replace(re, "").trim();
      return phanConLai ? `${phanConLai} ${hauTo}` : ten;
    }
  }
  return ten;
}

// 11 nhóm ngành (NGANH_HOP_LE, lib/types.ts) là GIÁ TRỊ THẬT gửi lên API/khớp dữ liệu backend -
// KHÔNG đổi giá trị, chỉ đổi NHÃN hiển thị (giống cách "cơ sở"→"Trung bình" đã làm ở ResultsPanel).
// Theo đúng 11 ngành chuẩn GICS mà hệ thống dùng.
export const NHAN_NGANH: Record<NgonNgu, Record<string, string>> = {
  vi: {
    "Bất động sản": "Bất động sản",
    "Chăm sóc sức khỏe": "Chăm sóc sức khỏe",
    "Công nghệ thông tin": "Công nghệ thông tin",
    "Công nghiệp": "Công nghiệp",
    "Dịch vụ truyền thông": "Dịch vụ truyền thông",
    "Nguyên vật liệu": "Nguyên vật liệu",
    "Năng lượng": "Năng lượng",
    "Tiêu dùng không thiết yếu": "Tiêu dùng không thiết yếu",
    "Tiện ích": "Tiện ích",
    "Tài chính": "Tài chính",
    "thiết yếu": "Tiêu dùng thiết yếu",
  },
  en: {
    "Bất động sản": "Real Estate",
    "Chăm sóc sức khỏe": "Health Care",
    "Công nghệ thông tin": "Information Technology",
    "Công nghiệp": "Industrials",
    "Dịch vụ truyền thông": "Communication Services",
    "Nguyên vật liệu": "Materials",
    "Năng lượng": "Energy",
    "Tiêu dùng không thiết yếu": "Consumer Discretionary",
    "Tiện ích": "Utilities",
    "Tài chính": "Financials",
    "thiết yếu": "Consumer Staples",
  },
};

export const BAN_DICH = {
  vi: {
    common: {
      all: "Tất cả",
      allExchanges: "Tất cả sàn",
      allSectors: "Tất cả ngành",
      notFound: "Không tìm thấy.",
      close: "Đóng",
      send: "Gửi",
      none: "-",
    },
    sidebar: {
      tagline: "Xếp hạng & phân tích cổ phiếu Việt Nam",
      rankings: "Xếp hạng",
      trends: "Xu hướng",
      performance: "Hiệu suất",
      assistant: "Trợ lý",
      collapse: "Thu gọn",
      collapseAria: "Thu gọn sidebar",
      expandAria: "Mở rộng sidebar",
      openMenuAria: "Mở menu điều hướng",
      closeMenuAria: "Đóng menu điều hướng",
      themeToggleAria: "Chuyển chế độ sáng/tối",
      languageToggleAria: "Chuyển ngôn ngữ",
    },
    footer: {
      disclaimer: "Dữ liệu mang tính tham khảo, không phải khuyến nghị mua, bán hay nắm giữ chứng khoán.",
      dataAsOf: (ngay: string) => ` · Dữ liệu tính đến ${ngay}`,
      serverError: (loi: string) => `Không kết nối được máy chủ dữ liệu: ${loi}`,
    },
    rankingsPage: {
      title: "Tổng quan",
      subtitle: "Xếp hạng & phân tích cổ phiếu Việt Nam",
    },
    statCards: {
      topTicker: "Mã dẫn đầu",
      rankScoreSub: (v: string) => `Điểm xếp hạng ${v}`,
      watchedCount: "Số mã theo dõi",
      watchedSub: "Trên HOSE và HNX",
      lastUpdate: "Cập nhật lần cuối",
      lastUpdateSub: "Ngày dữ liệu gần nhất",
    },
    rankingPanel: {
      heading: "Bảng xếp hạng",
      headingTooltip:
        "Bộ lọc sàn/ngành/công ty áp dụng trong phạm vi top đã lấy về, có thể trả về ít dòng hơn mức hiển thị đã chọn.",
      dataAsOf: (ngay: string) => `Dữ liệu tính đến ${ngay}`,
      colRank: "Hạng",
      colTicker: "Mã",
      colCompany: "Công ty",
      colSector: "Ngành",
      colExchange: "Sàn",
      colScore: "Điểm xếp hạng",
      colTrend: "Xu hướng",
      noMatch: "Không có mã nào khớp bộ lọc đã chọn.",
      loadingTitle: "Đang tải bảng xếp hạng…",
      loadingSub: "Hệ thống đang lấy kết quả xếp hạng mới nhất cho bộ lọc đã chọn.",
    },
    filterBar: {
      date: "Ngày",
      chooseDate: "Chọn ngày",
      exchange: "Sàn",
      sector: "Ngành",
      company: "Công ty",
      timeframe: "Khung thời gian",
      topDisplay: "Hiển thị top",
      days: (n: number) => `${n} ngày`,
      searchPlaceholder: "Tìm mã hoặc tên công ty…",
      chooseTicker: "Chọn mã cổ phiếu…",
      allOf: (nhan: string) => `Tất cả ${nhan.toLowerCase()}`,
      ticker: "Mã cổ phiếu",
      tickerFilteredByDate: "Danh sách đã được lọc theo ngày đang chọn",
    },
    dateCalendar: {
      selected: (ngay: string) => `Đã chọn: ${ngay}`,
      notSelected: "Chưa chọn ngày - bấm một ngày còn bấm được trên lịch.",
    },
    trendsPage: {
      title: "Xu hướng",
      subtitle: "Biểu đồ giá và dự báo xu hướng theo mã cổ phiếu",
      priceChartOf: "Biểu đồ giá của",
      scrollHint: "cuộn chuột trên biểu đồ để phóng to/thu nhỏ",
      chooseTickerToView: "Chọn một mã cổ phiếu để xem biểu đồ.",
      loadingPriceTitle: "Đang tải dữ liệu giá…",
      loadingPriceSub: (ma: string) => `Đang lấy dữ liệu giá của ${ma} trong giai đoạn kiểm tra.`,
      loadingForecastTitle: "Đang tải dự báo xu hướng…",
      loadingForecastSub: (ma: string) => `Đang tính xác suất tăng/giảm cho ${ma} tại ngày đã chọn.`,
      forecastOf: (ma: string) => `Dự báo xu hướng của ${ma}`,
      dataDate: (ngay: string, hang: number) => `Ngày dữ liệu: ${ngay} · hạng ${hang} trong bảng xếp hạng`,
      probUp: "Khả năng tăng",
      probFlat: "Khả năng đi ngang",
      probDown: "Khả năng giảm",
      estimateDisclaimer: "Đây là ước tính của mô hình, không phải xác suất đã được hiệu chỉnh tuyệt đối.",
    },
    candlestick: {
      showAll: "Xem toàn bộ",
      open: "Mở",
      high: "Cao",
      low: "Thấp",
      close: "Đóng",
      volume: "Khối lượng",
    },
    performancePage: {
      title: "Hiệu suất",
      subtitle: "So sánh hiệu suất chiến lược xếp hạng với các mốc đối chứng, đã trừ chi phí giao dịch.",
      costLevel: "Mức chi phí",
      costLow: "Thấp",
      costBase: "Trung bình",
      costHigh: "Cao",
      strategyA1: "Chiến lược xếp hạng",
      strategyB0: "Trung bình thị trường",
      strategyB2: "Động lượng (Momentum)",
      loadingTitle: "Đang tính toán hiệu suất chiến lược…",
      loadingSub: "Hệ thống đang tổng hợp kết quả kiểm tra cho cấu hình bộ lọc đã chọn.",
      periodCaption: (tu: string, den: string) => `Giai đoạn ${tu} đến ${den}`,
      scrollHint: "Vuốt ngang để xem đủ cột →",
      summaryHeading: "Giải thích số liệu",
      kpiReturn: "Lợi nhuận năm hoá (sau phí)",
      kpiWinRate: "Tỷ lệ mã thắng thị trường",
      kpiMaxDrawdown: "Mức sụt giảm tối đa từng gặp",
      bullet1: (strategy: string, ret: string) =>
        `Nếu áp dụng ${strategy} xuyên suốt giai đoạn kiểm tra, danh mục đạt lợi nhuận trung bình ${ret}/năm sau khi đã trừ chi phí giao dịch.`,
      bullet2Higher: (b0: string, diff: string) =>
        `So với việc chỉ đơn giản nắm giữ đều toàn bộ thị trường (${b0}/năm), chiến lược này cao hơn ${diff} điểm phần trăm mỗi năm.`,
      bullet2Lower: (b0: string, diff: string) =>
        `So với việc chỉ đơn giản nắm giữ đều toàn bộ thị trường (${b0}/năm), chiến lược này thấp hơn ${diff} điểm phần trăm mỗi năm.`,
      bullet3: (pct: string) =>
        `Trung bình, ${pct} số mã được chọn trong danh sách xếp hạng mỗi lần có lợi suất cao hơn mức trung bình thị trường chung tại cùng thời điểm.`,
      bullet4: (pct: string) =>
        `Rủi ro: nếu nắm giữ xuyên suốt, danh mục từng có lúc giảm tới ${pct} so với đỉnh gần nhất trước đó - đây là mức lỗ tạm thời lớn nhất đã xảy ra trong giai đoạn kiểm tra, không phải mức lỗ trung bình.`,
      summaryDisclaimer:
        "Toàn bộ số liệu trên là kết quả đo trên dữ liệu lịch sử đã đóng băng, không phải khuyến nghị mua, bán hay nắm giữ cổ phiếu.",
      methodologyHeading: "Các số liệu này được tính như thế nào?",
      methodologySub: "Cách hệ thống đo lường và so sánh hiệu suất chiến lược, giải thích từng bước.",
      methodologySteps: [
        {
          tieuDe: '1. Kiểm tra theo kiểu "tịnh tiến theo thời gian" (walk-forward)',
          noiDung:
            "Tại mỗi ngày quyết định trong giai đoạn kiểm tra, mô hình CHỈ được dùng dữ liệu đã xảy ra TRƯỚC ngày đó để chấm điểm/xếp hạng cổ phiếu - không được thấy trước bất kỳ dữ liệu tương lai nào. Toàn bộ số liệu trên trang này là kết quả gộp lại từ rất nhiều lần lặp lại quy trình này xuyên suốt giai đoạn kiểm tra, không phải tính một lần duy nhất.",
        },
        {
          tieuDe: "2. Hệ số thông tin (IC) được tính như thế nào",
          noiDung:
            "Mỗi ngày quyết định: so sánh THỨ TỰ mô hình xếp hạng các mã (mã nào được chấm điểm cao hơn) với THỨ TỰ lợi suất THỰC TẾ xảy ra sau đó (sau đúng khung thời gian h đã chọn) - tính một hệ số đo mức độ hai thứ tự này khớp nhau. Con số hiển thị trên trang là giá trị trung bình của hệ số này qua toàn bộ các ngày quyết định trong giai đoạn kiểm tra.",
        },
        {
          tieuDe: "3. Độ chính xác Top-K được tính như thế nào",
          noiDung:
            "Mỗi ngày quyết định: lấy đúng K mã được xếp hạng cao nhất, chờ đúng khung thời gian h đã chọn, rồi kiểm tra có bao nhiêu trong số K mã đó có lợi suất CAO HƠN mức trung bình toàn bộ thị trường cùng thời điểm - tính tỷ lệ phần trăm cho ngày đó. Con số hiển thị là trung bình của tỷ lệ này qua toàn bộ các ngày quyết định.",
        },
        {
          tieuDe: "4. Lợi nhuận, Sharpe, Rút vốn tối đa, Tỷ lệ xoay vòng",
          noiDung:
            "Bốn số liệu này đến từ việc GIẢ LẬP thực sự nắm giữ danh mục theo chiến lược: mỗi khi tới ngày quyết định, bán danh mục cũ và mua lại đúng K mã mới theo xếp hạng, có trừ phí giao dịch/trượt giá theo đúng mức chi phí đang chọn ở bộ lọc. Nối chuỗi lợi suất của tất cả các lần cập nhật trong suốt giai đoạn kiểm tra lại với nhau, từ đó tính ra: lợi nhuận quy đổi theo năm, tỷ số Sharpe (lợi nhuận so với mức biến động), mức sụt giảm lớn nhất từng xảy ra trên đường giá trị danh mục (đỉnh so với đáy), và tỷ lệ phần trăm danh mục bị thay đổi ở mỗi lần cập nhật (turnover).",
        },
        {
          tieuDe: "5. Hai mốc đối chứng (Trung bình thị trường, Động lượng) dùng để làm gì",
          noiDung:
            'Để biết chiến lược xếp hạng có thực sự tốt hơn những cách làm đơn giản khác hay không, hệ thống tính thêm hai mốc so sánh theo ĐÚNG cùng một cách (cùng giai đoạn, cùng khung thời gian, cùng mức chi phí): "Trung bình thị trường" là nắm giữ đồng đều TẤT CẢ mã đang có trên thị trường tại mỗi ngày, không chọn lọc gì; "Động lượng" là một cách chọn mã quen thuộc khác, chỉ dựa vào việc mã nào ĐÃ tăng giá tốt gần đây, không dùng tới mô hình học máy.',
        },
      ],
      tableCaption: "bảng số liệu chi tiết - hover vào biểu tượng (i) để xem giải thích",
      colStrategy: "Chiến lược",
      colIC: "Hệ số thông tin (IC)",
      colICTip:
        "Đo mức độ mô hình xếp hạng đúng thứ tự tốt/xấu của các cổ phiếu - càng gần 1 (hoặc -1) thì dự báo càng chính xác, 0 nghĩa là không có giá trị dự báo.",
      colPrecision: "Độ chính xác Top-K",
      colPrecisionTip:
        "Trong các mã được chọn ở mỗi lần xếp hạng, tỷ lệ phần trăm có lợi suất cao hơn mức trung bình thị trường chung tại cùng thời điểm.",
      colReturn: "Lợi nhuận năm hoá (ròng phí)",
      colReturnTip: "Mức lợi nhuận trung bình mỗi năm nếu áp dụng chiến lược trong suốt giai đoạn kiểm tra, đã trừ chi phí giao dịch.",
      colSharpe: "Tỷ số Sharpe (ròng phí)",
      colSharpeTip: "Đo lợi nhuận đạt được so với mức độ rủi ro (biến động) phải chấp nhận - số càng cao, hiệu quả trên mỗi đơn vị rủi ro càng tốt.",
      colMdd: "Rút vốn tối đa",
      colMddTip:
        "Mức sụt giảm lớn nhất của danh mục tính từ đỉnh gần nhất xuống đáy trong giai đoạn kiểm tra - số càng nhỏ (gần 0) thì rủi ro càng thấp.",
      colTurnover: "Tỷ lệ xoay vòng",
      colTurnoverTip: "Tỷ lệ danh mục bị thay đổi (mua/bán) ở mỗi lần cập nhật - càng cao thì càng tốn chi phí giao dịch.",
      badgeICStrong: "Tín hiệu rõ",
      badgeICWeakPositive: "Tín hiệu nhẹ",
      badgeICWeak: "Tín hiệu yếu",
      badgeAboveRandom: "Cao hơn ngẫu nhiên",
      badgeNearRandom: "Gần mức ngẫu nhiên",
      badgeBelowRandom: "Thấp hơn ngẫu nhiên",
      badgeGood: "Tốt",
      badgeFair: "Khá",
      badgeAverage: "Trung bình",
      badgePoor: "Kém",
    },
    assistantPage: {
      title: "Trợ lý",
      subtitle: "Hỏi về xếp hạng, xu hướng, hoặc hiệu suất chiến lược - đồng bộ với khung chat nổi.",
    },
    chatbot: {
      panelTitle: "Trợ lý Rankfolio",
      panelSub: "Mỗi câu hỏi được trả lời độc lập",
      closeAria: "Đóng khung chat",
      openAria: "Mở trợ lý",
      closeOpenAria: "Đóng trợ lý",
      you: "Bạn",
      assistantName: "Trợ lý Rankfolio",
      typing: "Đang trả lời…",
      welcome: "Hỏi về xếp hạng cổ phiếu, xu hướng thị trường, hoặc hiệu suất chiến lược.",
      inputPlaceholder: "Nhập câu hỏi…",
      send: "Gửi",
    },
  },
  en: {
    common: {
      all: "All",
      allExchanges: "All exchanges",
      allSectors: "All sectors",
      notFound: "No results found.",
      close: "Close",
      send: "Send",
      none: "-",
    },
    sidebar: {
      tagline: "Vietnam Stock Rankings & Insights",
      rankings: "Rankings",
      trends: "Trends",
      performance: "Performance",
      assistant: "Assistant",
      collapse: "Collapse",
      collapseAria: "Collapse sidebar",
      expandAria: "Expand sidebar",
      openMenuAria: "Open navigation menu",
      closeMenuAria: "Close navigation menu",
      themeToggleAria: "Toggle light/dark mode",
      languageToggleAria: "Switch language",
    },
    footer: {
      disclaimer: "Data is for reference only and is not a recommendation to buy, sell, or hold any security.",
      dataAsOf: (ngay: string) => ` · Data as of ${ngay}`,
      serverError: (loi: string) => `Could not connect to the data server: ${loi}`,
    },
    rankingsPage: {
      title: "Overview",
      subtitle: "Vietnam Stock Rankings & Analysis",
    },
    statCards: {
      topTicker: "Top-ranked ticker",
      rankScoreSub: (v: string) => `Rank score ${v}`,
      watchedCount: "Tickers tracked",
      watchedSub: "Across HOSE and HNX",
      lastUpdate: "Last updated",
      lastUpdateSub: "Most recent data date",
    },
    rankingPanel: {
      heading: "Rankings table",
      headingTooltip:
        "Exchange/sector/company filters apply within the already-fetched top results, so the table may return fewer rows than the selected display count.",
      dataAsOf: (ngay: string) => `Data as of ${ngay}`,
      colRank: "Rank",
      colTicker: "Ticker",
      colCompany: "Company",
      colSector: "Sector",
      colExchange: "Exchange",
      colScore: "Rank score",
      colTrend: "Trend",
      noMatch: "No ticker matches the selected filters.",
      loadingTitle: "Loading rankings…",
      loadingSub: "Fetching the latest rankings for the selected filters.",
    },
    filterBar: {
      date: "Date",
      chooseDate: "Choose a date",
      exchange: "Exchange",
      sector: "Sector",
      company: "Company",
      timeframe: "Timeframe",
      topDisplay: "Show top",
      days: (n: number) => `${n} days`,
      searchPlaceholder: "Search ticker or company name…",
      chooseTicker: "Choose a ticker…",
      allOf: (nhan: string) => `All ${nhan.toLowerCase()}`,
      ticker: "Ticker",
      tickerFilteredByDate: "List filtered to the selected date",
    },
    dateCalendar: {
      selected: (ngay: string) => `Selected: ${ngay}`,
      notSelected: "No date selected - pick an enabled date on the calendar.",
    },
    trendsPage: {
      title: "Trends",
      subtitle: "Price chart and trend forecast by ticker",
      priceChartOf: "Price chart of",
      scrollHint: "scroll on the chart to zoom in/out",
      chooseTickerToView: "Choose a ticker to view its chart.",
      loadingPriceTitle: "Loading price data…",
      loadingPriceSub: (ma: string) => `Fetching price data for ${ma} over the test period.`,
      loadingForecastTitle: "Loading trend forecast…",
      loadingForecastSub: (ma: string) => `Computing the up/down probability for ${ma} on the selected date.`,
      forecastOf: (ma: string) => `Trend forecast for ${ma}`,
      dataDate: (ngay: string, hang: number) => `Data date: ${ngay} · rank ${hang} in the rankings table`,
      probUp: "Probability of rising",
      probFlat: "Probability of flat",
      probDown: "Probability of falling",
      estimateDisclaimer: "This is a model estimate, not a fully calibrated probability.",
    },
    candlestick: {
      showAll: "View all",
      open: "Open",
      high: "High",
      low: "Low",
      close: "Close",
      volume: "Volume",
    },
    performancePage: {
      title: "Performance",
      subtitle: "Compare the ranking strategy's performance against benchmark baselines, net of trading costs.",
      costLevel: "Cost level",
      costLow: "Low",
      costBase: "Average",
      costHigh: "High",
      strategyA1: "Ranking strategy",
      strategyB0: "Market average",
      strategyB2: "Momentum",
      loadingTitle: "Computing strategy performance…",
      loadingSub: "Aggregating backtest results for the selected configuration.",
      periodCaption: (tu: string, den: string) => `Period ${tu} to ${den}`,
      scrollHint: "Swipe to see all columns →",
      summaryHeading: "Plain-language summary",
      kpiReturn: "Annualized return (net)",
      kpiWinRate: "Share of picks beating the market",
      kpiMaxDrawdown: "Worst drawdown observed",
      bullet1: (strategy: string, ret: string) =>
        `Applying the ${strategy} throughout the test period, the portfolio earned an average return of ${ret}/year after trading costs.`,
      bullet2Higher: (b0: string, diff: string) =>
        `Compared with simply holding the whole market equally (${b0}/year), this strategy is ${diff} percentage points higher per year.`,
      bullet2Lower: (b0: string, diff: string) =>
        `Compared with simply holding the whole market equally (${b0}/year), this strategy is ${diff} percentage points lower per year.`,
      bullet3: (pct: string) =>
        `On average, ${pct} of the tickers selected in each ranking round went on to beat the overall market return over the same period.`,
      bullet4: (pct: string) =>
        `Risk: if held continuously, the portfolio at one point dropped by ${pct} from its most recent peak - this is the largest temporary loss observed during the test period, not the average loss.`,
      summaryDisclaimer:
        "All figures above are measured on frozen historical data and are not a recommendation to buy, sell, or hold any security.",
      methodologyHeading: "How are these figures calculated?",
      methodologySub: "How the system measures and compares strategy performance, explained step by step.",
      methodologySteps: [
        {
          tieuDe: "1. Walk-forward testing",
          noiDung:
            "At every decision date in the test period, the model is ONLY allowed to use data that occurred BEFORE that date to score/rank stocks - it never sees any future data. Every figure on this page is the aggregate result of repeating this process many times throughout the test period, not a single one-off calculation.",
        },
        {
          tieuDe: "2. How the Information Coefficient (IC) is computed",
          noiDung:
            "On each decision date: the ORDER in which the model ranks tickers (which ticker scored higher) is compared with the ORDER of the ACTUAL returns that followed (after exactly the chosen timeframe h) - a coefficient is computed to measure how well the two orderings match. The figure shown is the average of this coefficient across every decision date in the test period.",
        },
        {
          tieuDe: "3. How Top-K accuracy is computed",
          noiDung:
            "On each decision date: take exactly the top K highest-ranked tickers, wait the chosen timeframe h, then check how many of those K tickers had a return HIGHER than the overall market average at the same time - this gives a percentage for that day. The figure shown is the average of that percentage across every decision date.",
        },
        {
          tieuDe: "4. Return, Sharpe, max drawdown, turnover",
          noiDung:
            "These four figures come from SIMULATING an actual portfolio run under the strategy: at every decision date, the old portfolio is sold and exactly K new tickers are bought per the ranking, with trading fees/slippage deducted at the selected cost level. Chaining the returns from every rebalance across the whole test period yields: the annualized return, the Sharpe ratio (return relative to volatility), the largest drawdown ever observed on the portfolio value curve (peak to trough), and the percentage of the portfolio replaced at each rebalance (turnover).",
        },
        {
          tieuDe: "5. What the two benchmarks (Market average, Momentum) are for",
          noiDung:
            'To check whether the ranking strategy actually beats simpler approaches, the system computes two benchmarks using the EXACT same process (same period, same timeframe, same cost level): "Market average" holds ALL tickers on the market equally at every date, with no selection at all; "Momentum" is another familiar selection approach that only picks tickers that have RECENTLY risen in price, without using any machine learning model.',
        },
      ],
      tableCaption: "detailed figures - hover the (i) icon for an explanation",
      colStrategy: "Strategy",
      colIC: "Information Coefficient (IC)",
      colICTip:
        "Measures how well the model ranks stocks from best to worst - closer to 1 (or -1) means a more accurate forecast; 0 means no predictive value.",
      colPrecision: "Top-K accuracy",
      colPrecisionTip:
        "Among the tickers picked in each ranking round, the percentage whose return beat the overall market average at the same time.",
      colReturn: "Annualized return (net)",
      colReturnTip: "The average yearly return from applying the strategy throughout the test period, net of trading costs.",
      colSharpe: "Sharpe ratio (net)",
      colSharpeTip: "Return earned relative to the risk (volatility) taken on - the higher, the better the risk-adjusted efficiency.",
      colMdd: "Max drawdown",
      colMddTip:
        "The largest drop from a recent peak to a trough in the test period - the closer to 0, the lower the risk.",
      colTurnover: "Turnover",
      colTurnoverTip: "The share of the portfolio replaced (bought/sold) at each rebalance - the higher, the more trading cost incurred.",
      badgeICStrong: "Strong signal",
      badgeICWeakPositive: "Mild signal",
      badgeICWeak: "Weak signal",
      badgeAboveRandom: "Above random",
      badgeNearRandom: "Near random",
      badgeBelowRandom: "Below random",
      badgeGood: "Good",
      badgeFair: "Fair",
      badgeAverage: "Average",
      badgePoor: "Poor",
    },
    assistantPage: {
      title: "Assistant",
      subtitle: "Ask about rankings, trends, or strategy performance - synced with the floating chat widget.",
    },
    chatbot: {
      panelTitle: "Rankfolio Assistant",
      panelSub: "Each question is answered independently",
      closeAria: "Close chat panel",
      openAria: "Open assistant",
      closeOpenAria: "Close assistant",
      you: "You",
      assistantName: "Rankfolio Assistant",
      typing: "Typing…",
      welcome: "Ask about stock rankings, market trends, or strategy performance.",
      inputPlaceholder: "Type a question…",
      send: "Send",
    },
  },
};

// KHÔNG dùng `as const` cho toàn bộ object trên - sẽ khiến mỗi chuỗi trở thành kiểu literal riêng,
// làm `BAN_DICH.vi` và `BAN_DICH.en` thành hai kiểu KHÔNG tương thích nhau (lỗi TS khi `t` cần nhận
// cả hai). `TuDien` ép mọi chuỗi về `string` thường, giữ nguyên các mảng/hàm lồng bên trong.
// `any` ở đây là idiom TS chuẩn để kiểm "T có phải một hàm hay không" bất kể chữ ký cụ thể (dùng
// `unknown` thay vì `any` sẽ gãy do hợp biến ngược chiều của tham số hàm) - giữ nguyên `T` khi khớp,
// không đệ quy vào "key" của hàm.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type HamBatKy = (...args: any[]) => any;
type RongChuoi<T> =
  T extends string
    ? string
    : T extends HamBatKy
      ? T
      : T extends readonly (infer U)[]
        ? readonly RongChuoi<U>[]
        : { [K in keyof T]: RongChuoi<T[K]> };
export type TuDien = RongChuoi<(typeof BAN_DICH)["vi"]>;
