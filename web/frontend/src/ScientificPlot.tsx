import createPlot from 'react-plotly.js/factory';
import Plotly from 'plotly.js-dist-min';

const Plot = createPlot(Plotly);

export default function ScientificPlot({data, layout}: {
  data: Plotly.Data[]; layout: Partial<Plotly.Layout>;
}) {
  return <Plot data={data} layout={{...layout, autosize: true}}
    config={{displaylogo: false, responsive: true}} useResizeHandler
    style={{width: '100%', height: '100%'}}/>;
}
