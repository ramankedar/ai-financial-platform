const express = require('express')
const YahooFinance = require('yahoo-finance2').default

const yahooFinance = new YahooFinance()

const app = express()
const port = 3000

app.use(express.json())

app.get('/', (req, res) => {
  res.send('Server is up and running!')
})

// Stock data
app.get('/stock/:symbol', async (req, res) => {
    try {
        const symbol = req.params.symbol

        const result = await yahooFinance.quote(symbol)

        const cleanData = {
            symbol: result.symbol,
            price: result.regularMarketPrice,
            high: result.regularMarketDayHigh,
            low: result.regularMarketDayLow,
            open: result.regularMarketOpen,
            previousClose: result.regularMarketPreviousClose,
            volume: result.regularMarketVolume
        }

        res.json(cleanData)

    } catch (error) {
        console.error(error)
        res.status(500).json({ error: 'Error fetching data'})
    }
})

// Historical data
app.get('/history/:symbol', async (req, res) => {
    try {
        const symbol = req.params.symbol

        const result = await yahooFinance.historical(symbol, {
            period1: '2023-01-01',
            period2: '2023-12-31'
        })

        res.json(result)

    } catch (error) {
        console.error(error)
        res.status(500).json({ error: 'Error fetching historical data' })
    }
})

app.listen(port, () => {
    console.log(`Server is running on http://localhost:${port}`)
})
