# Segmentação de clientes com RFV

Projeto de portfólio em construção: análise de transações de varejo online para agrupar clientes por recência, frequência de compras e valor monetário (RFV).

## Pergunta

Que perfis de comportamento de compra aparecem quando resumimos o histórico de cada cliente em recência, frequência e valor gasto?

## Método

1. Validar colunas, datas e valores; remover linhas duplicadas/incompletas.
2. Descartar faturas canceladas (identificadas pelo prefixo `C`) e linhas com quantidade ou preço não positivos.
3. Agregar por cliente: dias desde a última compra, número distinto de faturas e receita bruta das linhas válidas.
4. Aplicar transformação logarítmica às métricas assimétricas e padronizar as variáveis.
5. Comparar K-Means para k entre 2 e 7 usando silhouette score. O valor selecionado é uma heurística para investigação, não uma verdade de negócio.
6. Exportar perfis medianos para facilitar a interpretação.

## Requisitos

Python 3.10+ e pacotes `pandas`, `numpy`, `scikit-learn` e `matplotlib`.

```bash
python -m pip install pandas numpy scikit-learn matplotlib
```

## Dados

O script espera um CSV em `data/online_retail.csv` com as colunas `InvoiceNo`, `Quantity`, `InvoiceDate`, `UnitPrice` e `CustomerID` (colunas adicionais são aceitas). A cópia de trabalho usada para a análise está fora deste repositório. Antes de incluir ou redistribuir qualquer dataset, confirme a fonte original, os termos de uso e a atribuição exigida.

## Executar

```bash
python rfv_analysis.py
```

Os resultados vão para `outputs/`: `model_selection.csv`, `customer_segments.csv`, `segment_profiles.csv` e `silhouette_by_k.png`.

## Como ler RFV

- **Recência:** dias desde a compra mais recente; menor tende a indicar atividade mais recente.
- **Frequência:** quantidade de faturas distintas; maior indica mais compras observadas.
- **Valor monetário:** soma de quantidade × preço unitário; não representa lucro nem margem.

Os rótulos numéricos dos clusters são arbitrários. A interpretação deve comparar os perfis e o tamanho dos grupos, além de verificar estabilidade e utilidade para uma decisão real.

## Limitações e próximos passos

- O histórico observado não permite inferir intenção futura nem causalidade.
- K-Means favorece grupos aproximadamente compactos; os resultados podem mudar com janela temporal, transformações e tratamento de devoluções.
- O silhouette score não escolhe sozinho a segmentação mais útil. Investigar estabilidade temporal e validar perfis com contexto de negócio.
- Esta versão ainda precisa de execução reproduzível, revisão dos resultados e inclusão de fonte/licença dos dados antes da publicação.

## Créditos

Projeto original elaborado a partir de aprendizado em análise de dados e clusterização. O código e a documentação deste diretório foram reescritos para fins de portfólio; os materiais didáticos do curso não foram copiados.


## Prévia do dashboard

![Prévia do dashboard — dados fictícios](dashboard_preview.svg)

[Abrir dashboard demonstrativo](dashboard_preview.html). Os valores mostrados são ilustrativos; os resultados reais dependem da validação dos dados e da fonte.


